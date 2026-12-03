/**
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef DELTA_COMPRESS_H
#define DELTA_COMPRESS_H

#include <memory>

#include "neurstore/utils/tensor.h"

/**
 * Interface for a delta compression method
 */
class DeltaCompress {
public:
    explicit DeltaCompress(const double tolerance): tolerance_(tolerance) {
    }

    virtual ~DeltaCompress() = default;

    /**
     * @brief Compress a tensor
     * @param base_tensor The base tensor to calculate the delta
     * @param tensor The tensor to compress
     * @param shape The shape of the tensor
     * @return
     */
    virtual std::shared_ptr<TensorPacket> compress(
        const TensorType::VectorFloat64 &base_tensor,
        const TensorType::VectorFloat64 &tensor,
        const std::vector<int> &shape
    ) = 0;

    /**
     * @brief Decompress a tensor from a packet
     * @param base_tensor The base tensor to calculate the delta
     * @param t_packet The tensor packet to decompress
     * @return
     */
    virtual std::shared_ptr<TensorF64> decompress(
        const TensorType::VectorFloat64 &base_tensor,
        const std::shared_ptr<TensorPacket> &t_packet
    ) = 0;

    virtual std::shared_ptr<TensorF16> decompressF16(
        const TensorType::VectorFloat16 &base_tensor,
        const std::shared_ptr<TensorPacket> &t_packet
    ) = 0;

protected:
    double tolerance_;
};

#endif //DELTA_COMPRESS_H
