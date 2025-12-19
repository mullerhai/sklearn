package torch.geometric.nn;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;
import torch.geometric.Parameter;
public class DenseGINConv extends Module {
    private SequentialImpl mlp;
    private double eps;
    private boolean trainEps;
    private Tensor  epsParam; //Parameter

    public DenseGINConv(SequentialImpl mlp, boolean trainEps) {
        this.mlp = mlp;
        this.trainEps = trainEps;
        if (trainEps) {
            this.epsParam = torch.zeros(new long[]{1}); //new Parameter(
            register_parameter("epsParam", epsParam);
        }
        register_module("mlp", mlp);
    }

    public Tensor forward(Tensor x, Tensor adj) {
        // 1. Neighbor Sum: A @ X
        Tensor out = adj.matmul(x);

        // 2. Self: (1 + eps) * X
        Tensor scalarEps;
        if (trainEps) {
            scalarEps = epsParam.add(new Scalar(1.0));
        } else {
            scalarEps = torch.tensor( new Scalar(1.0 + eps)).to(x.device(), torch.ScalarType.Float);
        }

        // 3. Combine
        // out = out + x * (1+eps)
        out = out.add(x.mul(scalarEps));

        // 4. MLP
        return mlp.forward(out);
    }
}
