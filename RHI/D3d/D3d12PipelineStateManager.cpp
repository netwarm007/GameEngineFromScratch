#include "D3d12PipelineStateManager.hpp"

#include "AssetLoader.hpp"
#include "D3d12Utility.hpp"
#include "BaseApplication.hpp"

using namespace My;
using namespace std;

#define SHADER_ROOT "Shaders/HLSL/"
#define SHADER_SUFFIX ".cso"

static void loadShaders(D3d12PipelineState* pState) {
    // load the shaders
    Buffer vertexShader, pixelShader, geometryShader, computeShader;
    AssetLoader assetLoader;
    if (!pState->vertexShaderName.empty()) {
        vertexShader = assetLoader.SyncOpenAndReadBinary(
            (SHADER_ROOT + pState->vertexShaderName + SHADER_SUFFIX).c_str());
    }

    if (!pState->pixelShaderName.empty()) {
        pixelShader = assetLoader.SyncOpenAndReadBinary(
            (SHADER_ROOT + pState->pixelShaderName + SHADER_SUFFIX).c_str());
    }

    if (!pState->geometryShaderName.empty()) {
        geometryShader = assetLoader.SyncOpenAndReadBinary(
            (SHADER_ROOT + pState->geometryShaderName + SHADER_SUFFIX).c_str());
    }

    if (!pState->computeShaderName.empty()) {
        computeShader = assetLoader.SyncOpenAndReadBinary(
            (SHADER_ROOT + pState->computeShaderName + SHADER_SUFFIX).c_str());
    }

    pState->vertexShaderByteCode.BytecodeLength = vertexShader.GetDataSize();
    pState->vertexShaderByteCode.pShaderBytecode = vertexShader.MoveData();

    pState->pixelShaderByteCode.BytecodeLength = pixelShader.GetDataSize();
    pState->pixelShaderByteCode.pShaderBytecode = pixelShader.MoveData();

    pState->geometryShaderByteCode.BytecodeLength =
        geometryShader.GetDataSize();
    pState->geometryShaderByteCode.pShaderBytecode = geometryShader.MoveData();

    pState->computeShaderByteCode.BytecodeLength = computeShader.GetDataSize();
    pState->computeShaderByteCode.pShaderBytecode = computeShader.MoveData();
}

bool D3d12PipelineStateManager::InitializePipelineState(
    PipelineState** ppPipelineState) {
    D3d12PipelineState* pState = new D3d12PipelineState(**ppPipelineState);

    loadShaders(pState);

    *ppPipelineState = pState;

    return true;
}

void D3d12PipelineStateManager::DestroyPipelineState(
    PipelineState& pipelineState) {
    D3d12PipelineState* pPipelineState =
        dynamic_cast<D3d12PipelineState*>(&pipelineState);

    SafeRelease(&pPipelineState->pipelineState);
    pPipelineState->transparentPipelineState.Reset();
    SafeRelease(&pPipelineState->rootSignature);
    delete[] static_cast<const uint8_t*>(pPipelineState->vertexShaderByteCode.pShaderBytecode);
    delete[] static_cast<const uint8_t*>(pPipelineState->pixelShaderByteCode.pShaderBytecode);
    delete[] static_cast<const uint8_t*>(pPipelineState->geometryShaderByteCode.pShaderBytecode);
    delete[] static_cast<const uint8_t*>(pPipelineState->computeShaderByteCode.pShaderBytecode);
    pPipelineState->vertexShaderByteCode = {};
    pPipelineState->pixelShaderByteCode = {};
    pPipelineState->geometryShaderByteCode = {};
    pPipelineState->computeShaderByteCode = {};
}
