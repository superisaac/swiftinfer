// POST /v1/chat/completions (W1 to W4, Appendix C.1; plan 7.11).
//
// The handler validates, renders with the preset, generates through EngineHost, and writes either one JSON object or a stream.
// The stream's pieces are the text the StopMatcher releases: the concatenated deltas equal the non-streamed text, which is the
// invariant the tests check.

import Foundation

public enum ChatCompletions {
    public static func handle(
        _ request: HTTPRequest, host: EngineHost, responder: HTTPResponder, defaults: SamplingParams
    ) throws {
        let body = try RequestJSON.object(request.body, endpoint: "chat.completions")
        try ParameterPolicy.checkChat(body)
        let messages = try MessageConversion.chat(body)
        let maxNewTokens = try ParameterPolicy.maxNewTokens(body, default: host.defaultMaxTokens)
        let sampling = try ParameterPolicy.sampling(body, defaults: defaults)
        let stops = try ParameterPolicy.stop(body)
        let stream = RequestJSON.bool(body, "stream") ?? false
        let includeUsage = stream
            && (RequestJSON.dictionary(body, "stream_options").flatMap { RequestJSON.bool($0, "include_usage") } ?? false)
        let naming = ChatStreamNaming(id: identifier(), created: Int(Date().timeIntervalSince1970), model: host.info.modelName)
        var matcher = StopMatcher(stops)
        var emitted = ""

        if stream {
            try responder.beginStream(headers: ["Content-Type": "text/event-stream; charset=utf-8"])
            try responder.sendChatChunk(naming, choices: [
                ["index": 0, "delta": ["role": "assistant", "content": ""], "finish_reason": NSNull()],
            ], usage: nil)
        }

        do {
            let result = try host.generate(messages: messages, maxNewTokens: maxNewTokens, sampling: sampling) { piece in
                let (text, stopped) = matcher.append(piece)
                if !text.isEmpty {
                    emitted += text
                    if stream {
                        try responder.sendChatChunk(naming, choices: [
                            ["index": 0, "delta": ["content": text], "finish_reason": NSNull()],
                        ], usage: nil)
                    }
                }
                return !stopped
            }
            let tail = matcher.finish()
            if !tail.isEmpty {
                emitted += tail
                if stream {
                    try responder.sendChatChunk(naming, choices: [
                        ["index": 0, "delta": ["content": tail], "finish_reason": NSNull()],
                    ], usage: nil)
                }
            }
            let finish: String = (matcher.matched || result.finishReason == .eos) ? "stop" : "length"
            let usage = Self.usage(result)
            if stream {
                try responder.sendChatChunk(naming, choices: [
                    ["index": 0, "delta": [:], "finish_reason": finish],
                ], usage: nil)
                if includeUsage {
                    try responder.sendChatChunk(naming, choices: [], usage: usage)
                }
                try responder.finishChatStream()
            } else {
                let message: [String: Any] = ["role": "assistant", "content": emitted, "refusal": NSNull()]
                let choice: [String: Any] = ["index": 0, "message": message, "logprobs": NSNull(), "finish_reason": finish]
                let object: [String: Any] = [
                    "id": naming.id, "object": "chat.completion", "created": naming.created, "model": naming.model,
                    "choices": [choice], "usage": usage,
                ]
                try responder.sendJSON(status: 200, object: object)
            }
        } catch {
            if stream {
                // The status line is gone: the stream carries the error as a data payload (W4), then ends.
                let apiError = (error as? APIError) ?? APIError.internalError("\(error)")
                if let data = try? JSONSerialization.data(withJSONObject: apiError.object) {
                    try? responder.sendEvent(event: nil, data: String(decoding: data, as: UTF8.self))
                }
                try? responder.endStream()
                return
            }
            throw error
        }
    }

    static func usage(_ result: GenerationResult) -> [String: Any] {
        [
            "prompt_tokens": result.promptTokens,
            "completion_tokens": result.completionTokens,
            "total_tokens": result.promptTokens + result.completionTokens,
            "prompt_tokens_details": ["cached_tokens": result.cachedTokens],
        ]
    }

    public static func identifier() -> String {
        let hex = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        return "chatcmpl-" + hex.prefix(16)
    }
}
