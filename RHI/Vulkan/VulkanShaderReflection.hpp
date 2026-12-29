#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace My::VulkanShaderReflection {
struct DescriptorUse {
    uint32_t set = 0;
    uint32_t binding = 0;
};

// Returns descriptor bindings statically referenced by the entry point's
// reachable call tree.  Dead globals emitted by glslang are not reported, so
// pipeline descriptor set layouts can expose each binding only to the shader
// stages that actually access it.
inline std::vector<DescriptorUse> UsedDescriptorBindings(
    const void* data, size_t size, uint32_t executionModel, std::string_view entryPoint) {
    if (!data || size < 20 || size % 4) {
        throw std::invalid_argument("Invalid SPIR-V module for descriptor reflection");
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    const auto word = [bytes](size_t index) {
        uint32_t value;
        std::memcpy(&value, bytes + index * 4, sizeof(value));
        return value;
    };
    if (word(0) != 0x07230203u) {
        throw std::invalid_argument("Invalid SPIR-V magic for descriptor reflection");
    }
    struct FunctionBody {
        std::vector<uint32_t> refs;
        std::vector<uint32_t> calls;
    };
    struct Decorations {
        bool hasBinding = false;
        uint32_t binding = 0;
        uint32_t set = 0;
    };
    const size_t wordCount = size / 4;
    std::unordered_map<uint32_t, FunctionBody> functions;
    std::unordered_map<uint32_t, Decorations> decorations;
    std::vector<uint32_t> globalVariables;
    uint32_t entryFunction = 0;
    bool foundEntry = false;
    uint32_t currentFunction = 0;

    const auto addWord = [&](FunctionBody& body, size_t index, size_t length) {
        if (index < length) body.refs.push_back(word(index));
    };

    for (size_t offset = 5; offset < wordCount;) {
        const uint32_t instruction = word(offset);
        const uint32_t opcode = instruction & 0xffffu;
        const size_t length = instruction >> 16;
        if (!length || length > wordCount - offset) {
            throw std::invalid_argument("Truncated SPIR-V instruction during descriptor reflection");
        }
        if (opcode == 15) {  // OpEntryPoint
            if (length >= 4) {
                const size_t nameOffset = (offset + 3) * 4;
                const size_t nameBytes = (length - 3) * 4;
                const char* name = reinterpret_cast<const char*>(bytes + nameOffset);
                const char* end = static_cast<const char*>(std::memchr(name, '\0', nameBytes));
                if (end && word(offset + 1) == executionModel &&
                    std::string_view(name, static_cast<size_t>(end - name)) == entryPoint) {
                    entryFunction = word(offset + 2);
                    foundEntry = true;
                }
            }
        } else if (opcode == 71) {  // OpDecorate
            if (length >= 4) {
                const uint32_t target = word(offset + 1);
                const uint32_t decoration = word(offset + 2);
                if (decoration == 33) {  // Binding
                    auto& entry = decorations[target];
                    entry.hasBinding = true;
                    entry.binding = word(offset + 3);
                } else if (decoration == 34) {  // DescriptorSet
                    decorations[target].set = word(offset + 3);
                }
            }
        } else if (opcode == 59) {  // OpVariable
            if (currentFunction == 0) globalVariables.push_back(word(offset + 2));
        } else if (opcode == 54) {  // OpFunction
            currentFunction = word(offset + 2);
            functions.try_emplace(currentFunction);
        } else if (opcode == 56) {  // OpFunctionEnd
            currentFunction = 0;
        } else if (currentFunction != 0) {
            auto& body = functions[currentFunction];
            if (opcode == 57) {  // OpFunctionCall
                if (length > 3) {
                    body.calls.push_back(word(offset + 3));
                    for (size_t i = 3; i < length; ++i) addWord(body, offset + i, offset + length);
                }
            } else if (opcode == 12) {  // OpExtInst: literal instruction number at index 4
                addWord(body, offset + 3, offset + length);
                for (size_t i = 5; i < length; ++i) addWord(body, offset + i, offset + length);
            } else if (opcode == 81) {  // OpCompositeExtract: indices after composite are literals
                addWord(body, offset + 3, offset + length);
            } else if (opcode == 82 || opcode == 79) {  // OpCompositeInsert / OpVectorShuffle
                addWord(body, offset + 3, offset + length);
                addWord(body, offset + 4, offset + length);
            } else if (opcode == 8 || opcode == 317 || opcode == 246 || opcode == 247 ||
                       opcode == 248 || opcode == 249 || opcode == 253 || opcode == 255 ||
                       opcode == 251 || opcode == 225 || opcode == 224) {
                // Debug, merge/branch, switch literals and barriers carry no
                // descriptor pointer operands.
            } else if (opcode == 87 || opcode == 88 || opcode == 91 || opcode == 92) {
                // Sample implicit/explicit (and projective): optional image
                // operands mask literal follows the coordinate.
                addWord(body, offset + 3, offset + length);
                addWord(body, offset + 4, offset + length);
                for (size_t i = 6; i < length; ++i) addWord(body, offset + i, offset + length);
            } else if (opcode == 89 || opcode == 90 || opcode == 93 || opcode == 94) {
                addWord(body, offset + 3, offset + length);
                addWord(body, offset + 4, offset + length);
                addWord(body, offset + 5, offset + length);
                for (size_t i = 7; i < length; ++i) addWord(body, offset + i, offset + length);
            } else if (opcode == 95) {  // OpImageFetch
                addWord(body, offset + 3, offset + length);
                addWord(body, offset + 4, offset + length);
                for (size_t i = 6; i < length; ++i) addWord(body, offset + i, offset + length);
            } else if (opcode == 96 || opcode == 97) {  // OpImageGather / OpImageDrefGather
                addWord(body, offset + 3, offset + length);
                addWord(body, offset + 4, offset + length);
                addWord(body, offset + 5, offset + length);
                for (size_t i = 7; i < length; ++i) addWord(body, offset + i, offset + length);
            } else if (opcode == 98) {  // OpImageRead
                addWord(body, offset + 3, offset + length);
                addWord(body, offset + 4, offset + length);
                for (size_t i = 6; i < length; ++i) addWord(body, offset + i, offset + length);
            } else if (opcode == 99) {  // OpImageWrite: no result type/result id
                addWord(body, offset + 1, offset + length);
                addWord(body, offset + 2, offset + length);
                addWord(body, offset + 3, offset + length);
                for (size_t i = 5; i < length; ++i) addWord(body, offset + i, offset + length);
            } else if (opcode == 100) {  // OpImage
                addWord(body, offset + 3, offset + length);
            } else {
                for (size_t i = 1; i < length; ++i) addWord(body, offset + i, offset + length);
            }
        }
        offset += length;
    }
    if (!foundEntry || entryFunction == 0) {
        throw std::invalid_argument("SPIR-V entry point missing during descriptor reflection");
    }
    std::unordered_set<uint32_t> visited;
    std::unordered_set<uint32_t> refs;
    std::vector<uint32_t> pending{entryFunction};
    while (!pending.empty()) {
        const uint32_t function = pending.back();
        pending.pop_back();
        if (!visited.insert(function).second) continue;
        const auto it = functions.find(function);
        if (it == functions.end()) continue;
        refs.insert(it->second.refs.begin(), it->second.refs.end());
        pending.insert(pending.end(), it->second.calls.begin(), it->second.calls.end());
    }
    std::vector<DescriptorUse> result;
    for (const uint32_t variable : globalVariables) {
        if (!refs.contains(variable)) continue;
        const auto it = decorations.find(variable);
        if (it == decorations.end() || !it->second.hasBinding) continue;
        result.push_back({it->second.set, it->second.binding});
    }
    std::sort(result.begin(), result.end(), [](const DescriptorUse& a, const DescriptorUse& b) {
        return a.set != b.set ? a.set < b.set : a.binding < b.binding;
    });
    result.erase(std::unique(result.begin(), result.end(), [](const DescriptorUse& a, const DescriptorUse& b) {
        return a.set == b.set && a.binding == b.binding;
    }), result.end());
    return result;
}
}  // namespace My::VulkanShaderReflection
