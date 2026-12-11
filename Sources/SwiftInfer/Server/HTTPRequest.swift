// An incremental HTTP/1.1 request parser (plan 7.11 and W10; RFC 9112).
//
// It is fed bytes and returns one request when the body is complete. Hard limits and the request-smuggling guards are here:
// 16 KiB of headers, an explicit Content-Length (411 without one on a body method), a conflicting or duplicate length, and
// Transfer-Encoding on a request (501). Every failure is an APIError with the status the server should send.

import Foundation

public struct HTTPRequest: Equatable, Sendable {
    public let method: String
    /// The path without the query string.
    public let path: String
    public let query: String
    public let headers: [String: String]
    public let body: Data

    public init(method: String, path: String, query: String = "", headers: [String: String] = [:], body: Data = Data()) {
        self.method = method
        self.path = path
        self.query = query
        self.headers = headers
        self.body = body
    }

    public func header(_ name: String) -> String? { headers[name.lowercased()] }
}

public struct HTTPRequestParser {
    public static let maximumHeaderBytes = 16 * 1024

    private var buffer = Data()
    private var expectedBody: Int?
    private var head: HTTPRequest?
    private let maximumBody: Int

    public init(maximumBody: Int = 4 * 1024 * 1024) { self.maximumBody = maximumBody }

    /// True once the headers are complete and the request asks for 100 Continue before its body.
    public var expectsContinue: Bool {
        head?.header("expect")?.lowercased() == "100-continue"
    }

    /// Adds bytes and returns the request when its body is complete. Extra bytes after the body are ignored: the server closes
    /// the connection after one request, so pipelining is not supported.
    public mutating func feed(_ data: Data) throws -> HTTPRequest? {
        if head == nil {
            buffer.append(data)
            guard let end = Self.headerEnd(in: buffer) else {
                if buffer.count > Self.maximumHeaderBytes {
                    throw APIError(status: 431, message: "Request headers exceed \(Self.maximumHeaderBytes) bytes.",
                                   type: "invalid_request_error", code: "headers_too_large")
                }
                return nil
            }
            guard end <= Self.maximumHeaderBytes else {
                throw APIError(status: 431, message: "Request headers exceed \(Self.maximumHeaderBytes) bytes.",
                               type: "invalid_request_error", code: "headers_too_large")
            }
            let headerBytes = buffer[buffer.startIndex..<end]
            let request = try Self.parseHead(Data(headerBytes), maximumBody: maximumBody)
            let bodyStart = end + 4
            let remaining = buffer.count - bodyStart
            if let length = request.contentLength {
                expectedBody = length
                buffer = Data(buffer[(buffer.startIndex + bodyStart)...])
            } else {
                expectedBody = 0
                buffer = Data()
            }
            head = request
            _ = remaining
        } else if !data.isEmpty {
            buffer.append(data)
        }

        guard let request = head, let length = expectedBody else { return nil }
        guard buffer.count >= length else { return nil }
        let body = Data(buffer.prefix(length))
        head = nil
        buffer = Data()
        return HTTPRequest(method: request.method, path: request.path, query: request.query,
                           headers: request.headers, body: body)
    }

    private static func headerEnd(in data: Data) -> Int? {
        let marker = Data([13, 10, 13, 10])
        guard let range = data.range(of: marker) else { return nil }
        return data.distance(from: data.startIndex, to: range.lowerBound)
    }

    private static func parseHead(_ data: Data, maximumBody: Int) throws -> HTTPRequest {
        guard let text = String(data: data, encoding: .utf8) else {
            throw APIError.invalid("The request headers are not UTF-8.", code: "invalid_request")
        }
        let lines = text.components(separatedBy: "\r\n")
        guard let requestLine = lines.first else { throw APIError.invalid("Empty request.", code: "invalid_request") }
        let parts = requestLine.split(separator: " ", omittingEmptySubsequences: true)
        guard parts.count == 3 else { throw APIError.invalid("Malformed request line.", code: "invalid_request") }
        let method = String(parts[0]).uppercased()
        let target = String(parts[1])
        let version = String(parts[2])
        guard version == "HTTP/1.1" || version == "HTTP/1.0" else {
            throw APIError(status: 505, message: "Only HTTP/1.1 is supported.", code: "unsupported_version")
        }
        guard target.hasPrefix("/") else { throw APIError.invalid("The request target must start with '/'.", code: "invalid_request") }
        let path = target.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init) ?? "/"
        let query = target.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false).dropFirst().first.map(String.init) ?? ""

        var headers: [String: String] = [:]
        for line in lines.dropFirst() where !line.isEmpty {
            guard let colon = line.firstIndex(of: ":") else {
                throw APIError.invalid("Malformed header line.", code: "invalid_request")
            }
            let name = String(line[..<colon]).lowercased().trimmingCharacters(in: .whitespaces)
            let value = String(line[line.index(after: colon)...]).trimmingCharacters(in: .whitespaces)
            guard !name.isEmpty else { throw APIError.invalid("A header has no name.", code: "invalid_request") }
            if let existing = headers[name] {
                if name == "content-length" || existing != value {
                    throw APIError.invalid("Duplicate or conflicting '\(name)' header.", code: "invalid_request")
                }
            }
            headers[name] = value
        }

        if let encoding = headers["transfer-encoding"] {
            guard encoding.lowercased() == "identity" else {
                throw APIError(status: 501, message: "Transfer-Encoding is not supported.", code: "unsupported_transfer_encoding")
            }
            guard headers["content-length"] == nil else {
                throw APIError.invalid("Both Content-Length and Transfer-Encoding are present.", code: "invalid_request")
            }
        }
        var contentLength: Int?
        if let text = headers["content-length"] {
            guard let length = Int(text), length >= 0 else {
                throw APIError.invalid("Content-Length is not a non-negative integer.", param: "Content-Length", code: "invalid_request")
            }
            contentLength = length
        }
        if ["POST", "PUT", "PATCH"].contains(method), contentLength == nil {
            throw APIError(status: 411, message: "Content-Length is required.", code: "length_required")
        }
        if let length = contentLength, length > maximumBody {
            throw APIError(status: 413, message: "Request body is too large.", code: "body_too_large")
        }
        return HTTPRequest(method: method, path: path, query: query, headers: headers, body: Data())
    }
}

extension HTTPRequest {
    /// The length the parser used, recomputed from the header so the parsed value stays value-semantic.
    var contentLength: Int? { header("content-length").flatMap(Int.init) }
}
