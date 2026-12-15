// The HTTP server: listen, accept, one thread per connection, route, log (plan 7.11, D10, D13, R15).
//
// The listener binds loopback unless the caller says otherwise. Every request is one connection (`Connection: close`); a
// connection thread parses and validates on its own, and only the generation goes to the engine, which batches the requests that
// are running together (M13). Logging is one line per request and never the body, unless `--log-bodies` is given.

import Foundation

public struct ServeOptions: Sendable {
    public var host = "127.0.0.1"
    public var port: UInt16 = 8080
    public var apiKey: String?
    public var modelName: String?
    public var preset: ChatPreset?
    public var backend: BackendKind = .metal
    /// Positions per request (one slot's cache). nil: the model's context, at most what the backend can run.
    public var contextLength: Int?
    /// How many requests run at once, each in a KV cache slot of `contextLength` positions (M13). nil: `EngineHost.defaultSlots`.
    public var slots: Int?
    /// The most tokens one forward pass takes (M13). nil: 32, or the number of slots if that is more.
    public var batchTokens: Int?
    /// The most prompt tokens of one request in one forward pass: a longer prompt is prefilled in chunks beside the others' decoding.
    public var prefillChunk = SchedulerConfiguration().prefillChunk
    public var sampling = SamplingParams()
    public var maxTokens = 512
    public var logBodies = false
    public var maximumConnections = 64
    public var maximumBody = 4 * 1024 * 1024

    public init() {}
}

public final class Server: @unchecked Sendable {
    public let engine: EngineHost
    public let options: ServeOptions
    private let connectionLock = NSLock()
    private var connections = 0

    public init(engine: EngineHost, options: ServeOptions) {
        self.engine = engine
        self.options = options
    }

    /// Handles one parsed request. Public so that tests can drive the router without a socket.
    public func handle(_ request: HTTPRequest, responder: HTTPResponder) {
        let started = Date()
        let audit = AuditingResponder(responder)
        do {
            try authenticate(request)
            try route(request, to: audit)
        } catch let error as APIError {
            try? audit.sendError(error)
        } catch {
            try? audit.sendError(.internalError("\(error)"))
        }
        let milliseconds = Int(Date().timeIntervalSince(started) * 1000)
        let status = audit.status ?? 0
        FileHandle.standardError.write(Data("\(request.method) \(request.path) \(status) \(milliseconds) ms\(options.logBodies ? " body=\(request.body.count) B" : "")\n".utf8))
    }

    private func authenticate(_ request: HTTPRequest) throws {
        guard let key = options.apiKey, !key.isEmpty else { return }
        let header = request.header("authorization") ?? ""
        let prefix = "Bearer "
        guard header.hasPrefix(prefix) else { throw APIError.unauthorized() }
        let presented = Array(header.dropFirst(prefix.count).utf8)
        let expected = Array(key.utf8)
        var difference = UInt8(expected.count == presented.count ? 0 : 1)
        for index in 0..<max(expected.count, presented.count) {
            let a = index < expected.count ? expected[index] : 0
            let b = index < presented.count ? presented[index] : 0
            difference |= a ^ b
        }
        guard difference == 0 else { throw APIError.unauthorized() }
    }

    private func route(_ request: HTTPRequest, to responder: HTTPResponder) throws {
        let path = request.path
        if path == "/v1/models" {
            guard request.method == "GET" else { throw APIError.methodNotAllowed("GET") }
            try responder.sendJSON(status: 200, object: modelsObject())
            return
        }
        if path.hasPrefix("/v1/models/") {
            guard request.method == "GET" else { throw APIError.methodNotAllowed("GET") }
            let id = String(path.dropFirst("/v1/models/".count))
            guard id == engine.info.modelName else { throw APIError.notFound("The model '\(id)' does not exist.") }
            try responder.sendJSON(status: 200, object: modelObject())
            return
        }
        if path == "/v1/chat/completions" {
            guard request.method == "POST" else { throw APIError.methodNotAllowed("POST") }
            try ChatCompletions.handle(request, host: engine, responder: responder, defaults: options.sampling)
            return
        }
        if path == "/v1/responses" {
            guard request.method == "POST" else { throw APIError.methodNotAllowed("POST") }
            try Responses.handle(request, host: engine, responder: responder, defaults: options.sampling)
            return
        }
        throw APIError.notFound()
    }

    private func modelObject() -> [String: Any] {
        ["id": engine.info.modelName, "object": "model", "created": engine.info.created, "owned_by": "swiftinfer"]
    }

    private func modelsObject() -> [String: Any] {
        ["object": "list", "data": [modelObject()]]
    }

    /// Listens and serves until the process ends. `ready` is called with the bound port (useful for tests and scripts).
    public func run(ready: ((UInt16) -> Void)? = nil) throws {
        let listener = try Socket.listen(host: options.host, port: options.port)
        ready?(listener.port)
        let info = engine.info
        FileHandle.standardError.write(Data(
            ("swiftinfer serve: \(info.modelName) on http://\(options.host):\(listener.port), \(info.backend), "
             + "\(info.slots) slot\(info.slots == 1 ? "" : "s") of \(info.contextLength) positions, KV cache \(formatByteCount(info.kvCacheBytes))\n").utf8))
        while true {
            let client = try listener.accept()
            client.setTimeout(seconds: 15, forWriting: false)
            client.setTimeout(seconds: 30, forWriting: true)
            connectionLock.lock()
            let tooMany = connections >= options.maximumConnections
            if !tooMany { connections += 1 }
            connectionLock.unlock()
            if tooMany {
                try? SocketResponder(socket: client).sendError(.busy())
                client.close()
                continue
            }
            Thread.detachNewThread { [self] in
                defer {
                    client.close()
                    connectionLock.lock(); connections -= 1; connectionLock.unlock()
                }
                serveConnection(client)
            }
        }
    }

    private func serveConnection(_ client: Socket) {
        var parser = HTTPRequestParser(maximumBody: options.maximumBody)
        var sentContinue = false
        let responder = SocketResponder(socket: client)
        do {
            while true {
                let data = try client.readSome()
                if data.isEmpty { return }
                if let request = try parser.feed(data) {
                    handle(request, responder: responder)
                    return
                }
                if parser.expectsContinue && !sentContinue {
                    try client.writeAll(Data("HTTP/1.1 100 Continue\r\n\r\n".utf8))
                    sentContinue = true
                }
            }
        } catch let error as APIError {
            try? responder.sendError(error)
        } catch let error as SocketError {
            if case .timedOut(let what) = error, what == "read" { try? responder.sendError(.invalid("Request timed out.")) }
        } catch {
            try? responder.sendError(.internalError("\(error)"))
        }
    }
}

/// Forwards to the real responder and records the status, so the server can log it.
private final class AuditingResponder: HTTPResponder {
    private let inner: HTTPResponder
    private(set) var status: Int?
    init(_ inner: HTTPResponder) { self.inner = inner }

    func send(status: Int, headers: [String: String], body: Data) throws {
        self.status = status
        try inner.send(status: status, headers: headers, body: body)
    }
    func beginStream(headers: [String: String]) throws {
        status = 200
        try inner.beginStream(headers: headers)
    }
    func sendEvent(event: String?, data: String) throws { try inner.sendEvent(event: event, data: data) }
    func endStream() throws { try inner.endStream() }
}
