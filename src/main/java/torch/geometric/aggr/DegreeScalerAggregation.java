package torch.geometric.aggr;//package org.gnn.framework.aggr;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.utils.AggrUtils;
//import org.gnn.framework.utils.torch.geometric.utils.AggrUtils;
import java.util.List;

/**
 * 9. torch.geometric.aggr.DegreeScalerAggregation
 * PNA 中的 Scaler: Identity, Amplification, Attenuation
 * Formula: agg * (log(deg + 1) / avg_log_deg)
 */
public class DegreeScalerAggregation extends Aggregation {
    private double avgLogDeg; // 训练集上的平均度数对数 (预计算常数)
    private List<String> scalers; // "identity", "amplification", "attenuation"
    private Aggregation baseAggr; // 基础聚合器 (如 Mean)

    public DegreeScalerAggregation(double avgDeg, List<String> scalers, Aggregation baseAggr) {
        // avgLogDeg 近似为 log(avgDeg + 1)
        this.avgLogDeg = Math.log(avgDeg + 1);
        this.scalers = scalers;
        this.baseAggr = baseAggr;
        register_module("baseAggr", baseAggr);
    }

    @Override
    public Tensor forward(Tensor x, Tensor index, long dimSize) {
        // 1. 基础聚合
        Tensor agg = baseAggr.forward(x, index, dimSize);

        // 2. 计算度数
        Tensor deg = AggrUtils.compute_degree(index, dimSize);
        deg = deg.clamp_min(new Scalar(1.0));

        // 3. 计算 log(deg + 1)
        Tensor logDeg = deg.add(new Scalar(1.0)).log();

        // 4. 应用 Scalers
        TensorVector outputs = new TensorVector();

        for (String scaler : scalers) {
            if ("identity".equals(scaler)) {
                outputs.put(agg);
            } else if ("amplification".equals(scaler)) {
                // Formula: scale = log(deg+1) / avg
                // [优化] 改用乘法: scale = log(deg+1) * (1/avg)
                Tensor scale = logDeg.mul(new Scalar(1.0 / avgLogDeg));

                outputs.put(agg.mul(scale.unsqueeze(1)));
            } else if ("attenuation".equals(scaler)) {
                // Formula: scale = avg / log(deg+1)
                // ❌ 原崩溃代码: new Tensor(new Scalar(avg)).div(logDeg)
                // [修复] 改用倒数乘法: scale = (log(deg+1))^-1 * avg
                // reciprocal() 是求倒数 1/x
                Tensor scale = logDeg.reciprocal().mul(new Scalar(avgLogDeg));

                outputs.put(agg.mul(scale.unsqueeze(1)));
            }
        }

        return torch.cat(outputs, 1);
    }
//    @Override
    public Tensor forward2(Tensor x, Tensor index, long dimSize) {
        // 1. 基础聚合 (例如 Mean)
        Tensor agg = baseAggr.forward(x, index, dimSize); // [N, C]

        // 2. 计算度数
        Tensor deg = AggrUtils.compute_degree(index, dimSize); // [N]
        deg = deg.clamp_min(new Scalar(1.0)); // 避免 log(0)

        // 3. 计算 log(deg + 1)
        Tensor logDeg = deg.add(new Scalar(1.0)).log();

        // 4. 应用 Scalers 并拼接
        TensorVector outputs = new TensorVector();

        for (String scaler : scalers) {
            if ("identity".equals(scaler)) {
                outputs.put(agg);
            } else if ("amplification".equals(scaler)) {
                // scale = log(deg+1) / avg
                Tensor scale = logDeg.div(new Scalar(avgLogDeg));
                // 广播 scale: [N] -> [N, 1]
                outputs.put(agg.mul(scale.unsqueeze(1)));
            } else if ("attenuation".equals(scaler)) {
                // scale = avg / log(deg+1)
                Tensor scale = new Tensor(new Scalar(avgLogDeg)).div(logDeg);
                outputs.put(agg.mul(scale.unsqueeze(1)));
            }
        }

        return torch.cat(outputs, 1);
    }
}
