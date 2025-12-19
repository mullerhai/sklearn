package torch.geometric.utils;//package org.gnn.framework.utils;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

public class Scatter {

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