package torch.geometric;

import org.bytedeco.pytorch.Tensor;

public class Parameter extends org.bytedeco.pytorch.Tensor {
    public  Parameter(Tensor data) {
        this(data, true);
    }
    
    public Parameter(Tensor data, boolean requiresGrad) {
        super(data);
        set_requires_grad(requiresGrad);
    }
}
