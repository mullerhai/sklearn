package torch.geometric.nn.model;

import org.bytedeco.pytorch.*;
import torch.geometric.aggr.Aggregation;
import torch.geometric.aggr.DegreeScalerAggregation;
import torch.geometric.aggr.MultiAggregation;
import torch.geometric.nn.PNAConv;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
import java.util.List;

public class PNA extends Module {
    private ModuleListImpl convs;
    private ModuleListImpl batchNorms;

    public PNA(long inChannels, long hiddenChannels, long outChannels, int numLayers,
               double avgDeg, List<String> scalers, List<Aggregation> aggregators) {
        this.convs = new ModuleListImpl();
        this.batchNorms = new ModuleListImpl();

        // 计算 PNA 聚合后的膨胀维度
        int amplification = scalers.size() * aggregators.size();

        for (int i = 0; i < numLayers; i++) {
            long dimIn = (i == 0) ? inChannels : hiddenChannels;

            // 构建聚合器
            MultiAggregation multiAggr = new MultiAggregation(aggregators);
            DegreeScalerAggregation scalerAggr = new DegreeScalerAggregation(avgDeg, scalers, multiAggr);

            // PNAConv 输入维度是 dimIn，但聚合器输出是 dimIn * amplification
            // Linear 层负责将 dimIn * amplification 映射回 hiddenChannels
            PNAConv conv = new PNAConv(dimIn * amplification, hiddenChannels, scalerAggr);
            convs.register_module(String.valueOf(i), conv);

            batchNorms.register_module(String.valueOf(i), new BatchNorm1dImpl(hiddenChannels));
        }
    }
    // forward 略 (循环调用 conv -> bn -> relu)
}