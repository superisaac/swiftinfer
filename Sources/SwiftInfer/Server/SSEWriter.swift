// The two SSE dialects of the API, on top of an HTTPResponder (plan 7.11, W3, W4 and W7).
//
// Chat Completions sends `data: {json}` lines and ends with `data: [DONE]`; Responses sends `event: <type>` and `data: {json}`
// for each of its nine events. Both use one `sendEvent` per event, so an event is never split across chunks.

import Foundation

public struct ChatStreamNaming: Sendable {
    public let id: String
    public let created: Int
    public let model: String

    public init(id: String, created: Int, model: String) {
        self.id = id
        self.created = created
        self.model = model
    }
}

extension HTTPResponder {
    /// A Chat Completions chunk: choices is empty only for the usage chunk (W3).
    public func sendChatChunk(_ naming: ChatStreamNaming, choices: [[String: Any]], usage: Any?) throws {
        let object: [String: Any] = [
            "id": naming.id, "object": "chat.completion.chunk", "created": naming.created, "model": naming.model,
            "choices": choices, "usage": usage ?? NSNull(),
        ]
        let data = try JSONSerialization.data(withJSONObject: object)
        try sendEvent(event: nil, data: String(decoding: data, as: UTF8.self))
    }

    public func finishChatStream() throws {
        try sendEvent(event: nil, data: "[DONE]")
    }

    /// A Responses event: the type is both the SSE event name and the object's `type` (W7).
    public func sendResponseEvent(type: String, sequence: Int, fields: [String: Any]) throws {
        var object = fields
        object["type"] = type
        object["sequence_number"] = sequence
        let data = try JSONSerialization.data(withJSONObject: object)
        try sendEvent(event: type, data: String(decoding: data, as: UTF8.self))
    }
}
