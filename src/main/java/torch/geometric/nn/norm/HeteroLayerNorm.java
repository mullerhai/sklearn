package torch.geometric.nn.norm;

import org.bytedeco.pytorch.LayerNormImpl;
import org.bytedeco.pytorch.Tensor;

import java.util.HashMap;
import java.util.Map;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
/**
 * 6. torch.geometric.nn.norm.HeteroLayerNorm
 * 对每种节点类型应用独立的 LayerNorm
 */
public class HeteroLayerNorm extends Module {
    private Map<String, LayerNormImpl> lns;

    public HeteroLayerNorm(Map<String, Long> inChannelsMap) {
        super();
        this.lns = new HashMap<>();

        for (Map.Entry<String, Long> entry : inChannelsMap.entrySet()) {
            String nodeType = entry.getKey();
            Long channels = entry.getValue();

            LayerNormImpl ln = new LayerNormImpl(channels);
            lns.put(nodeType, ln);
            register_module("ln_" + nodeType, ln);
        }
    }

    public Map<String, Tensor> forward(Map<String, Tensor> xDict) {
        Map<String, Tensor> outDict = new HashMap<>();
        for (Map.Entry<String, Tensor> entry : xDict.entrySet()) {
            String nodeType = entry.getKey();
            Tensor x = entry.getValue();
            if (lns.containsKey(nodeType)) {
                outDict.put(nodeType, lns.get(nodeType).forward(x));
            } else {
                outDict.put(nodeType, x);
            }
        }
        return outDict;
    }
}