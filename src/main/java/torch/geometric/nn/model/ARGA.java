//package torch.geometric.nn.model;
//
//public class ARGA extends GAE {
//    private Module discriminator;
//
//    public ARGA(Module encoder, Module discriminator) {
//        super(encoder);
//        this.discriminator = discriminator;
//        register_module("discriminator", discriminator);
//    }
//
//    // 需要实现 discriminator loss (Real vs Fake Z)
//}