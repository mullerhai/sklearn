import java.io._
import scala.reflect.ClassTag
import scala.util.Random
import scala.collection.mutable.ArrayBuffer

// ==========================================
// 1. 核心接口定义 (Core Interfaces)
// ==========================================

/**
 * 为了确保 cross_validate 能通用，我们需要一个最小化的接口
 * 之前的模型 (LogisticRegression, KNN) 应该混入此特质
 */
trait Estimator[X, Y] extends Serializable:
  def fit(x: X, y: Y): this.type
  def predict(x: X): Y

// ==========================================
// 2. Scala 3 扩展工具 (Extensions)
// ==========================================

object SelectionUtils:
  /**
   * 扩展方法：允许使用索引数组直接切片
   * 使得 X.sliceBy(indices) 成为可能
   */
  extension [T: ClassTag](arr: Array[T])
    def sliceBy(indices: Array[Int]): Array[T] =
      val res = new Array[T](indices.length)
      var i = 0
      while i < indices.length do
        res(i) = arr(indices(i))
        i += 1
      res

  /**
   * 深拷贝工具：利用序列化机制克隆模型
   * 确保每个 Fold 训练互不干扰
   */
  def cloneEstimator[E <: Serializable](estimator: E): E =
    val bos = new ByteArrayOutputStream()
    val oos = new ObjectOutputStream(bos)
    try
      oos.writeObject(estimator)
    finally
      oos.close()

    val bis = new ByteArrayInputStream(bos.toByteArray)
    val ois = new ObjectInputStream(bis)
    try
      ois.readObject().asInstanceOf[E]
    finally
      ois.close()

// ==========================================
// 3. K-Fold 切分器
// ==========================================

class KFold(nSplits: Int = 5, shuffle: Boolean = false, randomState: Long = 42L):
  require(nSplits >= 2, "Number of splits must be at least 2.")

  /**
   * 生成切分索引迭代器
   * 返回 Iterator[(TrainIndices, TestIndices)]
   */
  def split(nSamples: Int): Iterator[(Array[Int], Array[Int])] =
    require(nSplits <= nSamples, "nSplits cannot be greater than nSamples")

    // 1. 初始化索引
    val indices = (0 until nSamples).toArray

    // 2. 洗牌 (如果需要)
    if shuffle then
      val rand = new Random(randomState)
      // Fisher-Yates shuffle
      for i <- nSamples - 1 to 1 by -1 do
        val j = rand.nextInt(i + 1)
        val temp = indices(i)
        indices(i) = indices(j)
        indices(j) = temp

    // 3. 计算每个 Fold 的大小
    // 前 nSamples % nSplits 个 fold 多分配 1 个样本
    val foldSizes = Array.fill(nSplits)(nSamples / nSplits)
    for i <- 0 until nSamples % nSplits do
      foldSizes(i) += 1

    // 4. 生成迭代器
    var current = 0
    foldSizes.iterator.map { foldSize =>
      val start = current
      val stop = current + foldSize

      val testIndices = indices.slice(start, stop)

      // 训练集 = 整体 - 测试集
      // 优化: 使用 System.arraycopy 或简单的数组拼接
      val trainIndices = new Array[Int](nSamples - foldSize)
      System.arraycopy(indices, 0, trainIndices, 0, start)
      System.arraycopy(indices, stop, trainIndices, start, nSamples - stop)

      current = stop
      (trainIndices, testIndices)
    }

// ==========================================
// 4. 交叉验证与数据集切分
// ==========================================

object ModelSelection:
  import SelectionUtils._

  /**
   * cross_validate (Scala 3 风格)
   * * @param estimator 实现了 Estimator 接口的模型
   * @param X 特征矩阵
   * @param y 标签数组
   * @param cv KFold 对象
   * @param scoring 评分函数 (y_true, y_pred) => Double
   */
  def crossValidate[E <: Estimator[Array[Array[Double]], Array[Double]]](
                                                                          estimator: E,
                                                                          X: Array[Array[Double]],
                                                                          y: Array[Double],
                                                                          cv: KFold,
                                                                          scoring: (Array[Double], Array[Double]) => Double
                                                                        ): Map[String, Array[Double]] =

    val scores = ArrayBuffer[Double]()
    val fitTimes = ArrayBuffer[Double]()
    val nSamples = X.length

    for (trainIdx, testIdx) <- cv.split(nSamples) do
      // 1. 克隆模型
      val modelClone = cloneEstimator(estimator)

      // 2. 切片数据 (使用 Scala 3 扩展方法)
      val X_train = X.sliceBy(trainIdx)
      val y_train = y.sliceBy(trainIdx)
      val X_test  = X.sliceBy(testIdx)
      val y_test  = y.sliceBy(testIdx)

      // 3. 训练与计时
      val t0 = System.nanoTime()
      modelClone.fit(X_train, y_train)
      val t1 = System.nanoTime()

      // 4. 预测与评分
      val y_pred = modelClone.predict(X_test)
      val score = scoring(y_test, y_pred)

      scores += score
      fitTimes += (t1 - t0) / 1e6 // 转毫秒

    Map(
      "test_score" -> scores.toArray,
      "fit_time_ms" -> fitTimes.toArray
    )

  /**
   * train_test_split
   * 单次切分数据集
   */
  def trainTestSplit(
                      X: Array[Array[Double]],
                      y: Array[Double],
                      testSize: Double = 0.25,
                      randomState: Long = 42L
                    ): (Array[Array[Double]], Array[Array[Double]], Array[Double], Array[Double]) =

    val nSamples = X.length
    val nTest = (nSamples * testSize).toInt

    // 生成随机索引
    val indices = (0 until nSamples).toArray
    val rand = new Random(randomState)

    // Fisher-Yates (Partial)
    // 只需要洗牌最后 nTest 个位置即可
    var i = nSamples - 1
    val limit = nSamples - 1 - nTest
    while i > limit do
      val j = rand.nextInt(i + 1)
      val temp = indices(i)
      indices(i) = indices(j)
      indices(j) = temp
      i -= 1

    val testIndices = indices.takeRight(nTest)
    val trainIndices = indices.dropRight(nTest)

    (
      X.sliceBy(trainIndices),
      X.sliceBy(testIndices),
      y.sliceBy(trainIndices),
      y.sliceBy(testIndices)
    )

// ==========================================
// 5. 适配器 (Adapters) - 关键！
// ==========================================

/**
 * 这是一个适配器，用于将你之前生成的模型 (例如 LogisticRegression)
 * 包装成 Estimator 接口，以便通过 Scala 3 的类型检查。
 * * 只要你的模型有 fit 和 predict 方法，就可以用这个包装。
 * 这种模式比 Scala 2 的 structural typing (Duck Typing) 性能更高且更安全。
 */
class EstimatorAdapter[M <: Serializable](val inner: M) extends Estimator[Array[Array[Double]], Array[Double]]:
  import scala.reflect.Selectable.reflectiveSelectable

  // 在 Scala 3 中，如果 inner 没有继承 Estimator 接口
  // 我们依然可以使用反射，但需要显式转换，或者建议直接修改原模型继承 Estimator。
  // 为了兼容之前的代码，这里演示反射调用的正确姿势：

  def fit(X: Array[Array[Double]], y: Array[Double]): this.type =
    // 动态调用 inner.fit(X, y)
    val method = inner.getClass.getMethod("fit", classOf[Array[Array[Double]]], classOf[Array[Double]])
    method.invoke(inner, X, y)
    this

  def predict(X: Array[Array[Double]]): Array[Double] =
    // 动态调用 inner.predict(X)
    val method = inner.getClass.getMethod("predict", classOf[Array[Array[Double]]])
    method.invoke(inner, X).asInstanceOf[Array[Double]]

// ==========================================
// 测试主程序
// ==========================================
@main def demoModelSelectionScala3(): Unit =
  println("--- Scala 3 ModelSelection torch.geometric.demo.Demo ---")

  // 1. 模拟数据
  val X = (0 until 20).map(i => Array(i.toDouble)).toArray
  val y = X.map(r => if r(0) > 10 then 1.0 else 0.0) //.flatten

  // 2. 测试 KFold 逻辑
  println("\n[KFold Split IDs]")
  val kf = new KFold(nSplits = 3, shuffle = true, randomState = 99L)

  // Scala 3 for-loop 语法
  var fold = 1
  for (train, test) <- kf.split(X.length) do
    println(s"Fold $fold | Train: ${train.length}, Test: ${test.length}")
    // println(s"  Test Indices: ${test.mkString(",")}")
    fold += 1

  // 3. 测试 train_test_split
  println("\n[Train Test Split]")
  val (xtr, xte, ytr, yte) = ModelSelection.trainTestSplit(X, y, testSize = 0.2)
  println(s"Train Size: ${xtr.length}, Test Size: ${xte.length}")

  // 4. 测试 cross_validate
  println("\n[Cross Validation]")

  // 定义一个符合 Estimator 接口的简单模型
  class SimpleKNN(k: Int) extends Estimator[Array[Array[Double]], Array[Double]]:
    var trainX: Array[Array[Double]] = _
    var trainY: Array[Double] = _

    def fit(X: Array[Array[Double]], y: Array[Double]): this.type =
      trainX = X
      trainY = y
      this

    def predict(X: Array[Array[Double]]): Array[Double] =
      X.map { x =>
        // 简单的最近邻
        var minDist = Double.MaxValue
        var label = 0.0
        for i <- trainX.indices do
          val d = math.abs(x(0) - trainX(i)(0))
          if d < minDist then
            minDist = d
            label = trainY(i)
        label
      }

  // 使用扩展方法 sliceBy 模拟准确率计算
  def accuracy(y1: Array[Double], y2: Array[Double]): Double =
    y1.zip(y2).count(_ == _).toDouble / y1.length

  val model = new SimpleKNN(k=1)

  val results = ModelSelection.crossValidate(
    model, X, y, cv = kf, scoring = accuracy
  )

  println(s"CV Scores: ${results("test_score").mkString(", ")}")
  println(s"Avg Score: ${results("test_score").sum / results("test_score").length}")