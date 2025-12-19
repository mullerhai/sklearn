package torch.geometric.nn.norm;

import org.bytedeco.pytorch.BatchNorm1dImpl;
import org.bytedeco.pytorch.Tensor;

public class BatchNorm extends Module {

    private BatchNorm1dImpl batchNorm;
    private boolean allowSingleElement;
    
    public BatchNorm(int inChannels, boolean allowSingleElement) {
        super();
        this.batchNorm = new BatchNorm1dImpl(inChannels);
        this.allowSingleElement = allowSingleElement;
    }
    
    @Override
    public Tensor forward(Tensor x) {
        long numElements = x.size(0);
        if (numElements == 1 && allowSingleElement) {
            boolean wasTraining = batchNorm.is_training();
            batchNorm.eval();
            Tensor result = x;
            var out =batchNorm.forward(x);
            if(wasTraining) {
                batchNorm.train(wasTraining);
            }
            return out;
        }
        return batchNorm.forward(x);
    }
}
