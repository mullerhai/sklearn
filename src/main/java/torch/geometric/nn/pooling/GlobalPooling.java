package torch.geometric.nn.pooling;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
import torch.geometric.utils.AggrUtils;

/**
 * Global Pooling (Readout) Functions
 * 将节点特征聚合为图特征 [N, C] -> [BatchSize, C]
 */
public class GlobalPooling {

    /**
     * Global Add Pooling (Sum)
     * batch: [N] 标识每个节点属于哪个图
     */
    public static Tensor global_add_pool(Tensor x, Tensor batch) {
        long batchSize = (batch == null) ? 1 : batch.max().item().toLong() + 1;
        if (batch == null) {
            // Sum dim=0 -> [1, C]
            return x.sum(new long[]{0}, true, new ScalarTypeOptional());
        }
        return AggrUtils.scatter(x, batch, batchSize, "sum");
    }

    /**
     * Global Mean Pooling (Average)
     */
    public static Tensor global_mean_pool(Tensor x, Tensor batch) {
        long batchSize = (batch == null) ? 1 : batch.max().item().toLong() + 1;
        if (batch == null) {
            return x.mean(new long[]{0}, true, new ScalarTypeOptional());
        }
        return AggrUtils.scatter(x, batch, batchSize, "mean");
    }

    /**
     * Global Max Pooling
     */
    public static Tensor global_max_pool(Tensor x, Tensor batch) {
        long batchSize = (batch == null) ? 1 : batch.max().item().toLong() + 1;
        if (batch == null) {
            return x.max(0, true).get0(); // max returns (values, indices)
        }
        // torch.geometric.utils.AggrUtils.scatter 实现了 scatter_max
        return AggrUtils.scatter(x, batch, batchSize, "max");
    }
}