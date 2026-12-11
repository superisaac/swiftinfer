// Request JSON, the parameter policy (plan 7.11 and D14), and the message conversion shared by both endpoints.
//
// W1 and W5: only the fields the engine can honor are accepted; a field that would change the output and that we cannot honor is
// a 400 naming it, fields that cannot change the output are ignored, and unknown fields are ignored for forward compatibility.
// Messages become `ChatMessage`s: `developer` is a system message, content is a string or a list of text parts, and anything
// non-text is refused.

import Foundation

public enum RequestJSON {
    public static func object(_ data: Data, endpoint: String) throws -> [String: Any] {
        guard !data.isEmpty else { return [:] }
        do {
            guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw APIError.invalid("The request body must be a JSON object.", code: "invalid_json")
            }
            return object
        } catch let error as APIError {
            throw error
        } catch {
            throw APIError.invalid("The request body is not valid JSON: \(error.localizedDescription)", code: "invalid_json")
        }
    }

    public static func string(_ object: [String: Any], _ key: String) -> String? { object[key] as? String }
    public static func bool(_ object: [String: Any], _ key: String) -> Bool? { object[key] as? Bool }
    public static func int(_ object: [String: Any], _ key: String) -> Int? {
        (object[key] as? NSNumber)?.intValue
    }
    public static func double(_ object: [String: Any], _ key: String) -> Double? {
        (object[key] as? NSNumber)?.doubleValue
    }
    public static func dictionary(_ object: [String: Any], _ key: String) -> [String: Any]? {
        object[key] as? [String: Any]
    }
    public static func array(_ object: [String: Any], _ key: String) -> [Any]? { object[key] as? [Any] }
}

public enum ParameterPolicy {
    /// Fields Chat Completions refuses, with the reason. `nil` means not present.
    public static let chatRejected = [
        "tools", "functions", "function_call", "response_format", "logprobs", "top_logprobs", "logit_bias",
        "audio", "modalities", "prediction", "web_search_options", "reasoning_effort",
    ]

    public static func checkChat(_ body: [String: Any]) throws {
        for field in chatRejected where body[field] != nil {
            throw APIError.unsupported(field, "This server does not implement it.")
        }
        if let toolChoice = body["tool_choice"] as? String, !["none", "auto"].contains(toolChoice) {
            throw APIError.unsupported("tool_choice", "Only 'none' and 'auto' are accepted.")
        }
        if let n = RequestJSON.int(body, "n"), n != 1 {
            throw APIError.unsupported("n", "Only one choice is generated.")
        }
        for field in ["frequency_penalty", "presence_penalty"] {
            if let value = RequestJSON.double(body, field), value != 0 {
                throw APIError.unsupported(field, "Penalties are not implemented.")
            }
        }
        if let format = RequestJSON.dictionary(body, "response_format"), RequestJSON.string(format, "type") != "text" {
            throw APIError.unsupported("response_format", "Only text output is generated.")
        }
    }

    /// Fields Responses refuses (W5, W7 and the M12 stateless decision D-12).
    public static let responsesRejected = [
        "tools", "conversation", "background", "reasoning", "include", "prompt", "max_tool_calls",
        "context_management", "previous_response_id",
    ]

    public static func checkResponses(_ body: [String: Any]) throws {
        for field in responsesRejected where body[field] != nil {
            if field == "previous_response_id" {
                throw APIError.unsupported(field, "This server is stateless, so a previous response cannot be continued.")
            }
            throw APIError.unsupported(field, "This server does not implement it.")
        }
        if let toolChoice = body["tool_choice"] as? String, !["none", "auto"].contains(toolChoice) {
            throw APIError.unsupported("tool_choice", "Only 'none' and 'auto' are accepted.")
        }
        if let text = RequestJSON.dictionary(body, "text") {
            if let format = RequestJSON.dictionary(text, "format"), RequestJSON.string(format, "type") != "text" {
                throw APIError.unsupported("text.format", "Only text output is generated.")
            }
        }
        if let truncation = RequestJSON.string(body, "truncation"), truncation != "disabled" {
            throw APIError.unsupported("truncation", "Only 'disabled' is accepted.")
        }
    }

    /// The effective sampling values, with the request first and the server defaults behind it (7.11 step 1).
    public static func sampling(_ body: [String: Any], defaults: SamplingParams) throws -> SamplingParams {
        var sampling = defaults
        if body["temperature"] != nil {
            guard let value = RequestJSON.double(body, "temperature"), value >= 0, value <= 2 else {
                throw APIError.invalid("'temperature' must be a number between 0 and 2.", param: "temperature")
            }
            sampling.temperature = value
        }
        if body["top_p"] != nil {
            guard let value = RequestJSON.double(body, "top_p"), value > 0, value <= 1 else {
                throw APIError.invalid("'top_p' must be a number above 0 and at most 1.", param: "top_p")
            }
            sampling.topP = value
        }
        if body["seed"] != nil {
            guard let value = RequestJSON.int(body, "seed"), value >= 0 else {
                throw APIError.invalid("'seed' must be a non-negative whole number.", param: "seed")
            }
            sampling.seed = UInt64(value)
        }
        if body["top_k"] != nil {
            guard let value = RequestJSON.int(body, "top_k"), value >= 0 else {
                throw APIError.invalid("'top_k' must be a non-negative whole number.", param: "top_k")
            }
            sampling.topK = value == 0 ? nil : value
        }
        if sampling.topK == nil && sampling.topP == nil && sampling.temperature == 0 { return .greedy }
        return sampling
    }

    public static func stop(_ body: [String: Any]) throws -> [String] {
        guard let value = body["stop"] else { return [] }
        if value is NSNull { return [] }
        if let text = value as? String {
            guard !text.isEmpty else { throw APIError.invalid("'stop' must not be empty.", param: "stop") }
            return [text]
        }
        guard let list = value as? [Any], (1...4).contains(list.count) else {
            throw APIError.invalid("'stop' must be a string or a list of 1 to 4 strings.", param: "stop")
        }
        return try list.map {
            guard let text = $0 as? String, !text.isEmpty else {
                throw APIError.invalid("Every 'stop' entry must be a non-empty string.", param: "stop")
            }
            return text
        }
    }

    /// `max_completion_tokens`, else `max_tokens`, else `max_output_tokens`, else the server default (7.11 step 3).
    public static func maxNewTokens(_ body: [String: Any], default fallback: Int) throws -> Int {
        for key in ["max_completion_tokens", "max_tokens", "max_output_tokens"] where body[key] != nil {
            guard let value = RequestJSON.int(body, key), value >= 0 else {
                throw APIError.invalid("'\(key)' must be a non-negative whole number.", param: key)
            }
            return value
        }
        return fallback
    }
}

public enum MessageConversion {
    public static func chat(_ body: [String: Any]) throws -> [ChatMessage] {
        guard let raw = body["messages"] as? [Any], !raw.isEmpty else {
            throw APIError.invalid("'messages' is required and must not be empty.", param: "messages")
        }
        return try raw.map { entry in
            guard let message = entry as? [String: Any], let role = RequestJSON.string(message, "role") else {
                throw APIError.invalid("Every message needs a 'role'.", param: "messages")
            }
            let mappedRole: String
            switch role {
            case "developer": mappedRole = "system"
            case "user", "assistant", "system": mappedRole = role
            default: throw APIError.unsupported("messages[].role", "Role '\(role)' is not supported.")
            }
            let content = try contentText(message["content"], param: "messages[].content")
            guard let chatRole = ChatRole(rawValue: mappedRole) else {
                throw APIError.invalid("Unknown role '\(role)'.", param: "messages")
            }
            return ChatMessage(role: chatRole, content: content)
        }
    }

    public static func responses(_ body: [String: Any]) throws -> (messages: [ChatMessage], instructions: String?) {
        let instructions = try body["instructions"].map { try contentText($0, param: "instructions") }
        var messages: [ChatMessage] = []
        if let instructions, !instructions.isEmpty { messages.append(ChatMessage(role: .system, content: instructions)) }
        guard let input = body["input"] else {
            throw APIError.invalid("'input' is required.", param: "input")
        }
        if let text = input as? String {
            messages.append(ChatMessage(role: .user, content: text))
        } else if let items = input as? [Any] {
            for (index, entry) in items.enumerated() {
                guard let item = entry as? [String: Any], let role = RequestJSON.string(item, "role") else {
                    throw APIError.invalid("Every input item needs a 'role'.", param: "input[\(index)]")
                }
                let mapped: ChatRole
                switch role {
                case "developer": mapped = .system
                case "user": mapped = .user
                case "assistant": mapped = .assistant
                case "system": mapped = .system
                default: throw APIError.unsupported("input[\(index)].role", "Role '\(role)' is not supported.")
                }
                messages.append(ChatMessage(role: mapped, content: try contentText(item["content"], param: "input[\(index)].content")))
            }
        } else {
            throw APIError.invalid("'input' must be a string or a list of items.", param: "input")
        }
        guard !messages.isEmpty else { throw APIError.invalid("'input' produced no messages.", param: "input") }
        return (messages, instructions)
    }

    /// A string, or a list of text parts. Anything else (images, audio, files) is refused by name.
    private static func contentText(_ value: Any?, param: String) throws -> String {
        if let text = value as? String { return text }
        if value is NSNull || value == nil { return "" }
        guard let parts = value as? [Any] else {
            throw APIError.invalid("'\(param)' must be a string or a list of text parts.", param: param)
        }
        var text = ""
        for (index, part) in parts.enumerated() {
            guard let object = part as? [String: Any], let type = RequestJSON.string(object, "type") else {
                throw APIError.invalid("Every content part needs a 'type'.", param: "\(param)[\(index)]")
            }
            guard type == "text" || type == "input_text" else {
                throw APIError.unsupported("\(param)[\(index)].type", "Only text parts are supported (got '\(type)').")
            }
            text += RequestJSON.string(object, "text") ?? ""
        }
        return text
    }
}

extension JSONSerialization {
    public static func compactString(_ object: Any) throws -> String {
        String(decoding: try data(withJSONObject: object, options: [.fragmentsAllowed]), as: UTF8.self)
    }
}
