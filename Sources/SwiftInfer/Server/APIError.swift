// The OpenAI error envelope (W8) and the status classes the server uses (plan 7.11).
//
// Every error is the same JSON object: {"error": {"message", "type", "param", "code"}}. All four keys are present; `param` and
// `code` are null when they do not apply. The HTTP status carries the class, and after a stream has started the same object is
// sent as an SSE error event instead (the status line is already gone).

import Foundation

public struct APIError: Error, Equatable, Sendable {
    public var status: Int
    public var message: String
    public var type: String
    public var param: String?
    public var code: String?

    public init(status: Int, message: String, type: String = "invalid_request_error", param: String? = nil, code: String? = nil) {
        self.status = status
        self.message = message
        self.type = type
        self.param = param
        self.code = code
    }

    public static func invalid(_ message: String, param: String? = nil, code: String? = nil) -> APIError {
        APIError(status: 400, message: message, param: param, code: code)
    }

    public static func unsupported(_ param: String, _ detail: String) -> APIError {
        APIError(status: 400, message: "Unsupported parameter: '\(param)'. \(detail)", param: param, code: "unsupported_parameter")
    }

    public static func unauthorized() -> APIError {
        APIError(status: 401, message: "Incorrect API key provided.", type: "invalid_request_error",
                 param: nil, code: "invalid_api_key")
    }

    public static func notFound(_ message: String = "Not found.") -> APIError {
        APIError(status: 404, message: message, code: "not_found")
    }

    public static func methodNotAllowed(_ allow: String) -> APIError {
        APIError(status: 405, message: "Method not allowed. Use \(allow).", code: "method_not_allowed")
    }

    public static func busy() -> APIError {
        APIError(status: 503, message: "The server is busy; retry shortly.", type: "server_error", code: "server_busy")
    }

    public static func internalError(_ message: String = "Internal server error.") -> APIError {
        APIError(status: 500, message: message, type: "server_error", code: "server_error")
    }

    /// The W8 object, with explicit nulls.
    public var object: [String: Any] {
        let body: [String: Any] = ["message": message, "type": type,
                                   "param": param.map { $0 as Any } ?? NSNull(),
                                   "code": code.map { $0 as Any } ?? NSNull()]
        return ["error": body]
    }
}
