package torch.geometric.utils;//package org.gnn.framework.utils;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

public class Scatter {

    /**
     * 实现 scatter_add (一比一还原 pytorch-scatter 逻辑)
     *
     * @param src     输入特征数据 [E, C]
     * @param index   索引张量 [E]
     * @param dim     聚合维度 (通常为 0)
     * @param dimSize 输出的第一维大小 (节点总数 N)
     * @return 聚合后的张量 [N, C]
     */
    public static Tensor scatter_add(Tensor src, Tensor index, long dim, long dimSize) {
        // 1. 构建输出形状 [N, C]
        long[] srcShape = src.shape();
        long[] outShape = new long[srcShape.length];
        System.arraycopy(srcShape, 0, outShape, 0, srcShape.length);
        outShape[(int) dim] = dimSize;

        // 2. 初始化全 0 输出张量
        Tensor out = torch.zeros(outShape, src.options());

        // 3. 准备 Index 广播
        // index 原本可能是 [E]，需要变为 [E, 1] 然后 expand 成 [E, C]
        // 这样才能与 src [E, C] 的每个元素对应
        Tensor expandedIndex = index;
        if (index.dim() < src.dim()) {
            for (int i = 0; i < src.dim() - index.dim(); i++) {
                expandedIndex = expandedIndex.unsqueeze(-1);
            }
        }
        expandedIndex = expandedIndex.expand_as(src);

        // 4. 调用 LibTorch 原生 scatter_add
        // 签名通常为: out.scatter_add(dim, index, src)
        // 注意：JavaCPP 封装的方法通常会直接修改 out 并返回
        return out.scatter_add(dim, expandedIndex, src);
    }

    // 1. 实现 scatter_mean
    public static Tensor scatter_mean(Tensor src, Tensor index, long dim, long dimSize) {
        // 创建与输出形状一致的 sum 张量
        long[] outShape = src.shape();
        outShape[(int) dim] = dimSize;
        Tensor out = torch.zeros(outShape, src.options());

        // 计算累加和
        out = out.scatter_add(dim, index.unsqueeze(-1).expand_as(src), src);

        // 计算每个 index 出现的次数 (Count)
        Tensor count = torch.zeros(outShape, src.options());
        Tensor ones = torch.ones_like(src);
        count = count.scatter_add(dim, index.unsqueeze(-1).expand_as(src), ones);

        // 防止除以 0
        return out.divide(count.clamp_min(new Scalar(1.0)));
    }

//    // 2. 实现 scatter_max
//    public static Tensor scatter_max2(Tensor src, Tensor index, long dim, long dimSize) {
//        // 初始化为极小值
//        long[] outShape = src.shape();
//        outShape[(int)dim] = dimSize;
//        Tensor out = torch.full(outShape, new Scalar(-1e38), src.options());
//
//        // 注意：LibTorch 原生的 scatter_ 并不直接支持 scatter_max 逻辑（那是 torch-scatter 的功能）
//        // 方案：使用 torch.amax 和 mask 模拟（性能略低）或使用特定的 C++ 算子
//        // 这里提供一个通用的模拟方法：
//        for (int i = 0; i < dimSize; i++) {
//            Tensor mask = index.eq(new Scalar(i));
//            if (mask.any().item().toBool()) {
//                Tensor maskedSrc = src.masked_select(mask.unsqueeze(-1).expand_as(src)).view(-1, src.size(-1));
//                out.select(dim, i).copy_(maskedSrc.amax(0));
//            }
//        }
//        return out;
//    }

    /**
     * 实现 scatter_max (兼容 JavaCPP amin/amax 签名)
     */
    public static Tensor scatter_max(Tensor src, Tensor index, long dim, long dimSize) {
        // 获取输出形状
        long[] srcShape = src.shape();
        long[] outShape = new long[srcShape.length];
        System.arraycopy(srcShape, 0, outShape, 0, srcShape.length);
        outShape[(int) dim] = dimSize;

        // 初始化为极小值
        Tensor out = torch.full(outShape, new Scalar(-1e38), src.options());

        for (int i = 0; i < dimSize; i++) {
            // 使用 Scalar 匹配 eq 签名
            Tensor mask = index.eq(new Scalar(i));

            // JavaCPP 中 any().item() 后通常使用 toBool()
            if (mask.any().item().toBool()) {
                // 1. 提取该 index 对应的节点特征
                // mask 需扩展到特征维度 [N, C]
                Tensor maskExpanded = mask.unsqueeze(-1).expand_as(src);
                Tensor maskedSrc = src.masked_select(maskExpanded).view(-1, src.size(-1));

                // 2. 调用 amax，传入 long[] 类型的 dim 参数
                // 根据你提供的签名：amax(long[] dim, boolean keepdim)
                Tensor maxVal = maskedSrc.amax(new long[]{0}, false);

                // 3. 拷贝回结果张量
                out.select((int) dim, i).copy_(maxVal);
            }
        }
        return out;
    }

    /**
     * 实现 scatter_min (兼容 JavaCPP amin/amax 签名)
     */
    public static Tensor scatter_min(Tensor src, Tensor index, long dim, long dimSize) {
        long[] srcShape = src.shape();
        long[] outShape = new long[srcShape.length];
        System.arraycopy(srcShape, 0, outShape, 0, srcShape.length);
        outShape[(int) dim] = dimSize;

        // 初始化为极大值
        Tensor out = torch.full(outShape, new Scalar(1e38), src.options());

        for (int i = 0; i < dimSize; i++) {
            Tensor mask = index.eq(new Scalar(i));

            if (mask.any().item().toBool()) {
                Tensor maskExpanded = mask.unsqueeze(-1).expand_as(src);
                Tensor maskedSrc = src.masked_select(maskExpanded).view(-1, src.size(-1));

                // 调用 amin，传入 long[] 类型的 dim 参数
                Tensor minVal = maskedSrc.amin(new long[]{0}, false);

                out.select((int) dim, i).copy_(minVal);
            }
        }
        return out;
    }

    // 3. 实现 scatter_min
//    public static Tensor scatter_min2(Tensor src, Tensor index, long dim, long dimSize) {
//        long[] outShape = src.shape();
//        outShape[(int)dim] = dimSize;
//        Tensor out = torch.full(outShape, new Scalar(1e38), src.options());
//
//        for (int i = 0; i < dimSize; i++) {
//            Tensor mask = index.eq(new Scalar(i));
//            if (mask.any().item().toBool()) {
//                Tensor maskedSrc = src.masked_select(mask.unsqueeze(-1).expand_as(src)).view(-1, src.size(-1));
//                out.select(dim, i).copy_(maskedSrc.amin(0));
//            }
//        }
//        return out;
//    }
    /**
     * 增强版 torch.geometric.utils.Scatter: 支持 sum, mean, max
     * @param src 输入数据 (消息) [E, F1, F2, ...]
     * @param index 目标索引 [E]
     * @param dimSize 目标节点的数量 (N)
     * @param reduce "add", "mean", "max"
     * @return 聚合后的 Tensor [N, F1, F2, ...]
     */
    public static Tensor scatter(Tensor src, Tensor index, long dimSize, String reduce) {
        // 1. 获取 src 的完整维度
        long[] srcShape = src.shape();

        // 2. 构建输出维度: 将第0维 (E) 替换为 dimSize (N)
        long[] outShape = new long[srcShape.length];
        outShape[0] = dimSize;
        System.arraycopy(srcShape, 1, outShape, 1, srcShape.length - 1);

        // 3. 初始化输出 Tensor
        Tensor out = torch.zeros(outShape, src.options());

        if (reduce.equals("add") || reduce.equals("sum")) {
            // Sum 聚合: 初始为 0，累加
            return out.index_add_(0, index, src);

        } else if (reduce.equals("mean")) {
            // Mean 聚合: Sum / Count
            Tensor sum = out.index_add_(0, index, src);

            // 计算 Count
            Tensor count = torch.zeros(new long[]{dimSize}, src.options());
            Tensor ones = torch.ones(new long[]{src.size(0)}, src.options());
            count.index_add_(0, index, ones);

            // 避免除以0
            count = count.clamp_min(new Scalar(1.0));

            // 广播维度以匹配 out
            for (int i = 1; i < outShape.length; i++) {
                count = count.unsqueeze(i);
            }

            return sum.div(count);

        } else if (reduce.equals("max")) {
            // Max 聚合: 初始为极小值
            // 如果初始化为0，那么所有负数特征都会错误地变成0
            out.fill_(new Scalar(-1.0e38)); // 填充接近 float 负无穷的值

            // 使用 index_reduce_ 进行 "amax" (argmax reduction)
            // 参数: dim, index, source, reduce_str, include_self
            return out.index_reduce_(0, index, src, "amax", false);
        }

        throw new UnsupportedOperationException("torch.geometric.utils.Scatter reduce='" + reduce + "' not implemented");
    }
    /**
     * 模仿 torch_scatter.scatter
     * @param src 输入数据 (消息) [E, F]
     * @param index 目标索引 [E]
     * @param dimSize 目标节点的数量 (N)
     * @param reduce "add", "mean", "max"
     * @return 聚合后的 Tensor [N, F]
     */
    /**
     * 增强版 torch.geometric.utils.Scatter: 自动适配多维特征
     * @param src 输入数据 (消息) [E, F1, F2, ...]
     * @param index 目标索引 [E]
     * @param dimSize 目标节点的数量 (N)
     * @param reduce "add", "mean", "max"
     * @return 聚合后的 Tensor [N, F1, F2, ...]
     */
    public static Tensor scatter1(Tensor src, Tensor index, long dimSize, String reduce) {
        // 1. 获取 src 的完整维度
        long[] srcShape = src.shape();

        // 2. 构建输出维度: 将第0维 (E) 替换为 dimSize (N)，保持后续维度不变
        // 例如: src [10, 2, 4] -> out [3, 2, 4]
        long[] outShape = new long[srcShape.length];
        outShape[0] = dimSize;
        System.arraycopy(srcShape, 1, outShape, 1, srcShape.length - 1);

        // 3. 初始化输出 Tensor
        Tensor out = torch.zeros(outShape, src.options());

        if (reduce.equals("add") || reduce.equals("sum")) {
            return out.index_add_(0, index, src);
        } else if (reduce.equals("mean")) {
            // Mean = Sum / Count
            Tensor sum = out.index_add_(0, index, src);

            // 4. 计算 Count (注意广播机制)
            // Count 只需要是 [N]，但为了除法，需要扩展维度到 [N, 1, 1...]
            Tensor count = torch.zeros(new long[]{dimSize}, src.options());
            Tensor ones = torch.ones(new long[]{src.size(0)}, src.options());
            count.index_add_(0, index, ones);

            // 避免除以0
            count = count.clamp_min(new Scalar(1.0));

            // 5. 调整 count 维度以进行广播除法
            // 如果 out 是 3D [N, H, C]，count 需要变成 [N, 1, 1]
            for (int i = 1; i < outShape.length; i++) {
                count = count.unsqueeze(i);
            }

            return sum.div(count);
        } else if (reduce.equals("max")) {
            throw new UnsupportedOperationException("torch.geometric.utils.Scatter max not implemented yet");
        }
        return out;
    }
    public static Tensor scatter2(Tensor src, Tensor index, long dimSize, String reduce) {
        // 初始化输出 Tensor，全0
        long features = src.size(1);
        Tensor out = torch.zeros(new long[]{dimSize, features}, src.options());

        if (reduce.equals("add") || reduce.equals("sum")) {
            // out.index_add_(0, index, src);
            return out.index_add_(0, index, src);
        } else if (reduce.equals("mean")) {
            // Mean = Sum / Count
            Tensor sum = out.index_add_(0, index, src);
            Tensor count = torch.zeros(new long[]{dimSize}, src.options());
            Tensor ones = torch.ones(new long[]{src.size(0)}, src.options());
            count.index_add_(0, index, ones);
            // 避免除以0
            count = count.clamp_min(new Scalar(1.0));
            return sum.div(count.unsqueeze(1));
        } else if (reduce.equals("max")) {
            // LibTorch 的 scatter_reduce 需要较新版本，或者手动实现
            // 这里为了简单，假设使用 scatter_add，实际生产需要完善 max 逻辑
            // 提示: 使用 torch.index_reduce_ (如果版本支持) 或循环 (不推荐)
            throw new UnsupportedOperationException("torch.geometric.utils.Scatter max not implemented yet");
        }
        return out;
    }
}