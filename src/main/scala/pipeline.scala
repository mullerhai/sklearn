import java.io.*
import scala.reflect.ClassTag

// ==========================================
// 1. 标准接口定义 (Standard Interfaces)
// ==========================================
// 为了让 Pipeline 能通用，我们需要统一之前的类行为。
// 在实际工程中，之前的 StandardScaler, LogisticRegression 等应继承这些 Trait。

object SklearnInterfaces {

  /** 所有步骤的基类 */
  trait BaseStep extends Serializable

  /** * 转换器接口 (如 StandardScaler, PCA) 
   * 特征: 输入 X, 输出 X_new
   */
  trait Transformer extends BaseStep {
    def fit(X: Array[Array[Double]], y: Array[Double] = null): this.type
    def transform(X: Array[Array[Double]]): Array[Array[Double]]

    // 默认的 fit_transform 实现
    def fit_transform(X: Array[Array[Double]], y: Array[Double] = null): Array[Array[Double]] = {
      fit(X, y)
      transform(X)
    }
  }

  /**
   * 预测器接口 (如 LogisticRegression, KMeans)
   * 特征: 输入 X, 输出 y_pred
   */
  trait Predictor extends BaseStep {
    def fit(X: Array[Array[Double]], y: Array[Double]): this.type
    def predict(X: Array[Array[Double]]): Array[Double] // 统一返回 Double 数组 (分类则为 0.0, 1.0)
  }
}

import SklearnInterfaces.*

// ==========================================
// 2. Pipeline 实现
// ==========================================

/**
 * Pipeline: 将多个转换器和一个最终估计器串联。
 * * @param steps 步骤列表，格式为 (Name, Estimator)
 */
class Pipeline(val steps: Seq[(String, BaseStep)]) extends BaseStep {

  // 方便获取步骤的 Map
  lazy val namedSteps: Map[String, BaseStep] = steps.toMap

  /**
   * Fit the pipeline.
   * 依次对前 N-1 个步骤调用 fit_transform，对最后一个步骤调用 fit。
   */
  def fit(X: Array[Array[Double]], y: Array[Double] = null): this.type = {
    var X_transformed = X

    // 1. 处理中间步骤 (Transforms)
    for ((name, step) <- steps.dropRight(1)) {
      step match {
        case t: Transformer =>
          X_transformed = t.fit_transform(X_transformed, y)
        case _ =>
          throw new IllegalArgumentException(s"Step '$name' is an intermediate step but does not implement 'Transformer'.")
      }
    }

    // 2. 处理最后一步 (Final Estimator)
    val (lastName, lastStep) = steps.last
    lastStep match {
      case p: Predictor =>
        if (y == null) throw new IllegalArgumentException(s"Last step '$lastName' is a Predictor but 'y' is null.")
        p.fit(X_transformed, y)
      case t: Transformer =>
        t.fit(X_transformed, y)
      case _ =>
        throw new IllegalArgumentException(s"Last step '$lastName' type not supported for fit.")
    }

    this
  }

  /**
   * Predict using the pipeline.
   * 依次调用 transform，最后调用 predict。
   */
  def predict(X: Array[Array[Double]]): Array[Double] = {
    var X_transformed = X

    // 1. 转换数据
    for ((name, step) <- steps.dropRight(1)) {
      step match {
        case t: Transformer =>
          X_transformed = t.transform(X_transformed)
        case _ =>
          throw new IllegalArgumentException(s"Step '$name' must be a Transformer for prediction.")
      }
    }

    // 2. 最终预测
    steps.last._2 match {
      case p: Predictor => p.predict(X_transformed)
      case _ => throw new IllegalArgumentException("Last step is not a Predictor, cannot call 'predict'.")
    }
  }

  /**
   * 如果最后一步也是 Transformer，则 Pipeline 可以作为 Transformer 使用
   */
  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    var X_transformed = X
    for ((_, step) <- steps) {
      step match {
        case t: Transformer => X_transformed = t.transform(X_transformed)
        case _ => throw new IllegalArgumentException("All steps must be Transformers to call 'transform'.")
      }
    }
    X_transformed
  }

  /**
   * 保存整个 Pipeline (包含所有子模型的状态)
   */
  def save(filePath: String): Unit = {
    val file = new File(filePath)
    if (file.getParentFile != null) file.getParentFile.mkdirs()
    val fos = new FileOutputStream(file)
    val oos = new ObjectOutputStream(fos)
    try {
      oos.writeObject(this)
      println(s"✅ Pipeline saved to $filePath")
    } finally {
      oos.close(); fos.close()
    }
  }
}

// 伴生对象：提供便捷构造方法
object Pipeline {
  def load(filePath: String): Pipeline = {
    val fis = new FileInputStream(filePath)
    val ois = new ObjectInputStream(fis)
    try {
      ois.readObject().asInstanceOf[Pipeline]
    } finally {
      ois.close(); fis.close()
    }
  }

  /**
   * 类似于 sklearn.pipeline.make_pipeline
   * 自动生成名称 (step1, step2...)
   */
  def makePipeline(steps: BaseStep*): Pipeline = {
    val namedSteps = steps.zipWithIndex.map { case (step, i) =>
      (s"step_${i + 1}", step)
    }
    new Pipeline(namedSteps)
  }
}

// ==========================================
// 3. 适配器 (Adapters)
// ==========================================
// 关键部分：为了让之前生成的 StandardScaler, PCA, LogisticRegression 
// 能被 Pipeline 识别，我们需要让它们“看起来”像 Transformer 或 Predictor。
// 在真实项目中，应该修改原始类去 extend Transformer。
// 这里我们使用 Scala 的 "Wrapper" 模式来快速适配。

object Adapters {

  // 假设之前的 StandardScaler 代码结构如下 (使用 Structural Types 模拟，实际中请直接修改原类继承 Transformer)
  type OldScaler = {
    def fit(X: Array[Array[Double]]): Any
    def transform(X: Array[Array[Double]]): Array[Array[Double]]
  }

  class ScalerAdapter(val inner: AnyRef) extends Transformer {
    // 使用反射调用 fit (因为旧代码 fit 不接受 y)
    def fit(X: Array[Array[Double]], y: Array[Double] = null): this.type = {
      val fitMethod = inner.getClass.getMethod("fit", classOf[Array[Array[Double]]])
      fitMethod.invoke(inner, X)
      this
    }
    def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
      val transMethod = inner.getClass.getMethod("transform", classOf[Array[Array[Double]]])
      transMethod.invoke(inner, X).asInstanceOf[Array[Array[Double]]]
    }
  }

  class PredictorAdapter(val inner: AnyRef) extends Predictor {
    def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
      val fitMethod = inner.getClass.getMethod("fit", classOf[Array[Array[Double]]], classOf[Array[Double]])
      fitMethod.invoke(inner, X, y)
      this
    }
    def predict(X: Array[Array[Double]]): Array[Double] = {
      val predMethod = inner.getClass.getMethod("predict", classOf[Array[Array[Double]]])
      predMethod.invoke(inner, X).asInstanceOf[Array[Double]]
    }
  }
}

// ==========================================
// 4. 集成测试 (torch.geometric.demo.Demo)
// ==========================================
// 为了演示，我必须在此处重写一个简化版的 Scaler 和 LR，并让它们继承标准接口
// 这样 Pipeline 才能直接工作，展示效果。

class MyStandardScaler extends Transformer {
  var mean: Array[Double] = _
  var std: Array[Double] = _

  def fit(X: Array[Array[Double]], y: Array[Double] = null): this.type = {
    println("  [Pipeline] Running MyStandardScaler.fit()...")
    val n = X.length
    val dim = X(0).length
    mean = Array.fill(dim)(0.0)
    for(r <- X; c <- 0 until dim) mean(c) += r(c)
    mean = mean.map(_ / n)

    std = Array.fill(dim)(0.0)
    for(r <- X; c <- 0 until dim) std(c) += math.pow(r(c) - mean(c), 2)
    std = std.map(v => math.sqrt(v / n))
    this
  }

  def transform(X: Array[Array[Double]]): Array[Array[Double]] = {
    X.map { row =>
      row.zipWithIndex.map { case (v, i) =>
        if (std(i) != 0) (v - mean(i)) / std(i) else v
      }
    }
  }
}

class MyLogisticRegression extends Predictor {
  var weights: Array[Double] = _

  def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
    println(s"  [Pipeline] Running MyLogisticRegression.fit() on ${X.length} samples...")
    // 简单的模拟训练：随机权重
    weights = Array.fill(X(0).length)(0.1)
    this
  }

  def predict(X: Array[Array[Double]]): Array[Double] = {
    X.map { row =>
      val z = row.zip(weights).map(t => t._1 * t._2).sum
      if (1.0 / (1.0 + math.exp(-z)) > 0.5) 1.0 else 0.0
    }
  }
}

@main def demoPipeline(): Unit = {
  // 1. 准备数据
  val X = Array(
    Array(100.0, 200.0), // 大数值，需要 Scaler
    Array(110.0, 210.0),
    Array(50.0, 50.0),
    Array(60.0, 60.0)
  )
  val y = Array(1.0, 1.0, 0.0, 0.0)

  // 2. 构建 Pipeline
  // 步骤: StandardScaler -> LogisticRegression
  println("--- 1. Constructing Pipeline ---")
  val pipe = new Pipeline(Seq(
    ("scaler", new MyStandardScaler()),
    ("clf", new MyLogisticRegression())
  ))

  // 3. 训练 (Fit)
  // 这会自动调用 scaler.fit -> scaler.transform -> clf.fit
  println("\n--- 2. Fitting Pipeline ---")
  pipe.fit(X, y)

  // 4. 预测 (Predict)
  // 这会自动调用 scaler.transform -> clf.predict
  println("\n--- 3. Predicting ---")
  val testX = Array(Array(105.0, 205.0), Array(55.0, 55.0))
  val preds = pipe.predict(testX)
  println(s"Predictions: ${preds.mkString(", ")}")

  // 5. 序列化测试
  println("\n--- 4. Saving & Loading Pipeline ---")
  pipe.save("models/my_pipeline.bin")

  val loadedPipe = Pipeline.load("models/my_pipeline.bin")
  val newPreds = loadedPipe.predict(testX)
  println(s"Loaded Pipeline Predictions: ${newPreds.mkString(", ")}")

  // 6. 使用 make_pipeline
  println("\n--- 5. make_pipeline helper ---")
  val autoPipe = Pipeline.makePipeline(new MyStandardScaler(), new MyLogisticRegression())
  println(s"Auto Step Names: ${autoPipe.namedSteps.keys.mkString(", ")}")
}