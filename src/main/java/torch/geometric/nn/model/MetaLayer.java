package torch.geometric.nn.model;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
//import org.gnn.framework.utils.torch.geometric.utils.AggrUtils;

public class MetaLayer extends Module {
    private Module edgeModel;
    private Module nodeModel;
    private Module globalModel;

    public MetaLayer(Module edgeModel, Module nodeModel, Module globalModel) {
        this.edgeModel = edgeModel;
        this.nodeModel = nodeModel;
        this.globalModel = globalModel;
        if(edgeModel!=null) register_module("edgeModel", edgeModel);
        if(nodeModel!=null) register_module("nodeModel", nodeModel);
        if(globalModel!=null) register_module("globalModel", globalModel);
    }

    /**
     * @param x Nodes [N, F_n]
     * @param edgeIndex [2, E]
     * @param edgeAttr Edges [E, F_e]
     * @param u Global [B, F_u]
     * @param batch [N]
     * @return {x_new, edge_attr_new, u_new}
     */
    public Tensor[] forward(Tensor x, Tensor edgeIndex, Tensor edgeAttr, Tensor u, Tensor batch) {
        Tensor row = edgeIndex.select(0, 0);
        Tensor col = edgeIndex.select(0, 1);

        // 1. Edge Update
        // src = x[row], dest = x[col]
        // input = cat(src, dest, edgeAttr, u[batch[row]])
        // edgeAttr_new = edgeModel(input)
        Tensor edgeAttrNew = edgeAttr; // (简化展示，需拼接)
        if (edgeModel != null) {
            // 实现拼接逻辑...
            // edgeAttrNew = edgeModel.forward(...);
        }

        // 2. Node Update
        // msg = scatter_add(edgeAttrNew, col)
        // input = cat(x, msg, u[batch])
        // x_new = nodeModel(input)
        Tensor xNew = x;
        if (nodeModel != null) {
            // ...
        }

        // 3. Global Update
        // input = cat(mean(x_new), mean(edge_attr_new), u)
        // u_new = globalModel(input)
        Tensor uNew = u;
        if (globalModel != null) {
            // ...
        }

        return new Tensor[]{xNew, edgeAttrNew, uNew};
    }
}