// HTTP responses and SSE framing (plan 7.11, W4 and W10).
//
// JSON responses are length-delimited with Content-Length. Streams use chunked transfer encoding, and each SSE event is written
// as one chunk in one write so that a reader sees an event whole. Every response says `Connection: close`; one request per
// connection keeps the parser and the lifecycle small.
//
// `HTTPResponder` is the seam the tests use: the network implementation writes to a Socket, the buffered one records the bytes.

import Foundation

public protocol HTTPResponder: AnyObject {
    func send(status: Int, headers: [String: String], body: Data) throws
    func beginStream(headers: [String: String]) throws
    /// One SSE event: optional `event:` line, then `data:`.
    func sendEvent(event: String?, data: String) throws
    func endStream() throws
}

public extension HTTPResponder {
    func sendJSON(status: Int, object: Any) throws {
        let body = try JSONSerialization.data(withJSONObject: object, options: [.fragmentsAllowed])
        try send(status: status, headers: ["Content-Type": "application/json; charset=utf-8"], body: body)
    }

    func sendError(_ error: APIError) throws {
        try sendJSON(status: error.status, object: error.object)
    }
}

public final class SocketResponder: HTTPResponder {
    private let socket: Socket
    public init(socket: Socket) { self.socket = socket }

    public func send(status: Int, headers: [String: String], body: Data) throws {
        var text = "HTTP/1.1 \(status) \(Self.reason(status))\r\n"
        var all = headers
        all["Content-Length"] = String(body.count)
        all["Connection"] = "close"
        for (name, value) in all.sorted(by: { $0.key < $1.key }) { text += "\(name): \(value)\r\n" }
        text += "\r\n"
        var data = Data(text.utf8)
        data.append(body)
        try socket.writeAll(data)
    }

    public func beginStream(headers: [String: String]) throws {
        var text = "HTTP/1.1 200 OK\r\n"
        var all = headers
        all["Content-Type"] = all["Content-Type"] ?? "text/event-stream; charset=utf-8"
        all["Cache-Control"] = "no-cache"
        all["Transfer-Encoding"] = "chunked"
        all["Connection"] = "close"
        for (name, value) in all.sorted(by: { $0.key < $1.key }) { text += "\(name): \(value)\r\n" }
        text += "\r\n"
        try socket.writeAll(Data(text.utf8))
    }

    public func sendEvent(event: String?, data: String) throws {
        var payload = ""
        if let event { payload += "event: \(event)\n" }
        payload += "data: \(data)\n\n"
        let bytes = Data(payload.utf8)
        // One chunk, one write: the chunk header and the event go out together.
        var chunk = Data(String(bytes.count, radix: 16).utf8)
        chunk.append(Data("\r\n".utf8))
        chunk.append(bytes)
        chunk.append(Data("\r\n".utf8))
        try socket.writeAll(chunk)
    }

    public func endStream() throws {
        try socket.writeAll(Data("0\r\n\r\n".utf8))
    }

    public static func reason(_ status: Int) -> String {
        switch status {
        case 200: return "OK"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 404: return "Not Found"
        case 405: return "Method Not Allowed"
        case 408: return "Request Timeout"
        case 411: return "Length Required"
        case 413: return "Payload Too Large"
        case 431: return "Request Header Fields Too Large"
        case 500: return "Internal Server Error"
        case 501: return "Not Implemented"
        case 503: return "Service Unavailable"
        case 505: return "HTTP Version Not Supported"
        default: return "Status"
        }
    }
}

/// Records what a handler sent, for tests; `failAfterEvents` makes the next event throw, which is how a disconnect is simulated.
public final class BufferedResponder: HTTPResponder {
    public private(set) var status: Int?
    public private(set) var headers: [String: String] = [:]
    public private(set) var body = Data()
    public private(set) var events: [(event: String?, data: String)] = []
    public var failAfterEvents: Int?

    public init() {}

    public func send(status: Int, headers: [String: String], body: Data) throws {
        self.status = status
        self.headers = headers
        self.body = body
    }

    public func beginStream(headers: [String: String]) throws {
        status = 200
        self.headers = headers
    }

    public func sendEvent(event: String?, data: String) throws {
        if let limit = failAfterEvents, events.count >= limit { throw SocketError.closed }
        events.append((event, data))
    }

    public func endStream() throws {}

    public var json: [String: Any]? {
        (try? JSONSerialization.jsonObject(with: body)) as? [String: Any]
    }
}
