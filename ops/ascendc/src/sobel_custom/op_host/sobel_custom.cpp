/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "sobel_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>
#include <iostream>


namespace optiling {
const uint32_t USE_CORE_NUM = 1;
const uint32_t BUFFER_NUM = 2;
const uint32_t tileNum = 8;
constexpr size_t SOBEL_INPUT_RANK = 4;
constexpr int64_t MIN_SOBEL_DIM = 2;
// tile切分块大小
const uint32_t h = 9;
const uint32_t w = 256;
const uint32_t c = 3;
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* inputTensor = context->GetInputTensor(0);
    const gert::StorageShape* x1_shape = context->GetInputShape(0);
    auto* rawTilingData = context->GetRawTilingData();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (inputTensor == nullptr || x1_shape == nullptr || rawTilingData == nullptr ||
        rawTilingData->GetData() == nullptr || currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& storageShape = x1_shape->GetStorageShape();
    if (storageShape.GetDimNum() != SOBEL_INPUT_RANK) {
        return ge::GRAPH_FAILED;
    }

    const int64_t maxInt32 = static_cast<int64_t>(INT32_MAX);
    const int64_t maxUint32 = static_cast<int64_t>(UINT32_MAX);
    int64_t data_sz = 1;
    for (size_t i = 0; i < SOBEL_INPUT_RANK; i++) {
        const int64_t dim = storageShape.GetDim(i);
        if (dim < 0 || dim > maxInt32) {
            return ge::GRAPH_FAILED;
        }
        if (dim > 0 && data_sz > maxInt32 / dim) {
            return ge::GRAPH_FAILED;
        }
        data_sz *= dim;
    }

    const int64_t H = storageShape.GetDim(1);
    const int64_t W = storageShape.GetDim(2);
    if (H < MIN_SOBEL_DIM || W < MIN_SOBEL_DIM) {
        return ge::GRAPH_FAILED;
    }

    const int64_t totalLength = inputTensor->GetShapeSize();
    if (totalLength < 0 || totalLength > maxUint32) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLengthU32 = static_cast<uint32_t>(totalLength);
    const uint32_t blockLength = totalLengthU32 / USE_CORE_NUM;
    const uint32_t tileLength = h * w * c;
    const uint32_t grayLength = h * w;

    SobelCustomTilingData tiling;
    tiling.set_size(static_cast<uint32_t>(data_sz));
    tiling.set_totalLength(totalLengthU32);
    tiling.set_blockLength(blockLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(tileLength);
    tiling.set_grayLength(grayLength);
    tiling.set_H(static_cast<uint32_t>(H));
    tiling.set_W(static_cast<uint32_t>(W));

    if (rawTilingData->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(1);
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());

    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    if (x1_shape == nullptr || y_shape == nullptr) {
        return GRAPH_FAILED;
    }

    constexpr size_t SOBEL_RANK = 4;
    constexpr int64_t KERNEL_BORDER = 2;
    constexpr int64_t UNKNOWN_RANK = -2;
    constexpr int64_t UNKNOWN_DIM = -1;
    if (x1_shape->GetDimNum() == 1 && x1_shape->GetDim(0) == UNKNOWN_RANK) {
        y_shape->SetDimNum(1);
        y_shape->SetDim(0, UNKNOWN_RANK);
        return GRAPH_SUCCESS;
    }
    if (x1_shape->GetDimNum() != SOBEL_RANK) {
        return GRAPH_FAILED;
    }

    const int64_t batch = x1_shape->GetDim(0);
    const int64_t height = x1_shape->GetDim(1);
    const int64_t width = x1_shape->GetDim(2);
    const int64_t channels = x1_shape->GetDim(3);
    if (batch < UNKNOWN_DIM || height < UNKNOWN_DIM || width < UNKNOWN_DIM || channels < UNKNOWN_DIM) {
        return GRAPH_FAILED;
    }
    if ((height != UNKNOWN_DIM && height < KERNEL_BORDER) ||
        (width != UNKNOWN_DIM && width < KERNEL_BORDER) ||
        (channels != UNKNOWN_DIM && channels < KERNEL_BORDER)) {
        return GRAPH_FAILED;
    }

    const int64_t output_channels = (channels == UNKNOWN_DIM) ? UNKNOWN_DIM : (channels - KERNEL_BORDER);
    const int64_t output_height = (height == UNKNOWN_DIM) ? UNKNOWN_DIM : (height - KERNEL_BORDER);
    const int64_t output_width = (width == UNKNOWN_DIM) ? UNKNOWN_DIM : (width - KERNEL_BORDER);

    // 设置输出的形状
    y_shape->SetDimNum(SOBEL_RANK);
    y_shape->SetDim(0, batch);           // batch
    y_shape->SetDim(1, output_channels); // channels
    y_shape->SetDim(2, output_height);   // height 20
    y_shape->SetDim(3, output_width);    // width 1026

    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}


namespace ops {
class SobelCustom : public OpDef {
public:
    explicit SobelCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirinx90", aicore_config);

    }
};

OP_ADD(SobelCustom);
}
