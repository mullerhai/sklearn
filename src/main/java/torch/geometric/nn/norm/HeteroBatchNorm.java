//package torch.geometric.nn.norm;
//
//import org.bytedeco.pytorch.*;
//import java.util.HashMap;
//import java.util.Map;
//import org.bytedeco.pytorch.Module;
//import org.bytedeco.pytorch.global.torch;
//import torch.geometric.Parameter;
///**
// * 5. HeteroBatchNorm
// * 对每种节点类型应用独立的 BatchNorm
// */
//public class HeteroBatchNorm extends Module {
//    private Map<String, BatchNorm> bns;
//
//    public HeteroBatchNorm(Map<String, Long> inChannelsMap) {
//        super();
//        this.bns = new HashMap<>();
//
//        for (Map.Entry<String, Long> entry : inChannelsMap.entrySet()) {
//            String nodeType = entry.getKey();
//            Long channels = entry.getValue();
//
//            BatchNorm bn = new BatchNorm(channels);
//            bns.put(nodeType, bn);
//
//            // 注册子模块，以便 Optimizer 识别参数
//            register_module("bn_" + nodeType, bn);
//        }
//    }
//
//    public Map<String, Tensor> forward(Map<String, Tensor> xDict) {
//        Map<String, Tensor> outDict = new HashMap<>();
//
//        for (Map.Entry<String, Tensor> entry : xDict.entrySet()) {
//            String nodeType = entry.getKey();
//            Tensor x = entry.getValue();
//
//            if (bns.containsKey(nodeType)) {
//                outDict.put(nodeType, bns.get(nodeType).forward(x));
//            } else {
//                // 如果没有对应的 BN，原样返回 (或报错，视需求而定)
//                outDict.put(nodeType, x);
//            }
//        }
//        return outDict;
//    }
//}
//
