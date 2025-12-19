import java.io.*
import scala.collection.mutable
import scala.reflect.ClassTag

/**
 * 仿 Sklearn 的 MultiLabelBinarizer 实现 (Scala 3)
 * * 用于处理多标签数据，将标签集合列表转换为二进制指示矩阵 (0/1 Matrix)。
 *
 * @tparam T 标签的类型 (如 String, Int)
 */
class MultiLabelBinarizer[T](using Ordering[T], ClassTag[T]) extends Serializable {

  // 存储所有已知的唯一标签 (类似于 sklearn 的 classes_)
  private var _classes: Option[Array[T]] = None

  // 优化查找速度的映射: Label -> Column Index
  private var _labelToIndex: Option[Map[T, Int]] = None

  /**
   * 获取模型已学习到的标签列表
   */
  def classes: Array[T] = _classes.getOrElse(throw new IllegalStateException("MultiLabelBinarizer is not fitted yet."))

  /**
   * Fit the model.
   * 扫描所有样本中的所有标签，确定唯一的标签集合并排序。
   *
   * @param y 输入数据，每个元素是一个标签集合 (Seq[T])
   */
  def fit(y: Seq[Seq[T]]): this.type = {
    // flatten 将所有样本的标签合并，distinct 去重，sorted 排序
    val distinctSorted = y.flatten.distinct.sorted.toArray
    _classes = Some(distinctSorted)
    _labelToIndex = Some(distinctSorted.zipWithIndex.toMap)
    this
  }

  /**
   * Fit and Transform.
   */
  def fit_transform(y: Seq[Seq[T]]): Array[Array[Int]] = {
    fit(y)
    transform(y)
  }

  /**
   * Transform the given label sets into a binary matrix.
   * * @param y 输入样本列表
   * @return 二维数组 (Matrix)，行数为样本数，列数为 classes 的长度。1 表示存在该标签，0 表示不存在。
   */
  def transform(y: Seq[Seq[T]]): Array[Array[Int]] = {
    checkFitted()
    val labelMap = _labelToIndex.get
    val numClasses = _classes.get.length
    val numSamples = y.length

    // 初始化全 0 矩阵
    val result = Array.ofDim[Int](numSamples, numClasses)

    // 填充矩阵
    for (i <- 0 until numSamples) {
      val sampleLabels = y(i)
      for (label <- sampleLabels) {
        // 查找标签对应的列索引
        labelMap.get(label) match {
          case Some(colIndex) =>
            result(i)(colIndex) = 1
          case None =>
          // Sklearn 的默认行为是忽略未知的标签 (fit 中没见过的标签)
          // 这里我们静默忽略，或者你可以选择打印日志
        }
      }
    }
    result
  }

  /**
   * Inverse Transform.
   * 将二进制矩阵转换回原始的标签集合。
   *
   * @param y 二进制矩阵 (Array[Array[Int]])
   * @return 原始标签集合的列表
   */
  def inverse_transform(y: Array[Array[Int]]): Array[Array[T]] = {
    checkFitted()
    val cls = _classes.get

    // 遍历每一行 (每一个样本)
    y.map { row =>
      if (row.length != cls.length) {
        throw new IllegalArgumentException(s"Expected dimension ${cls.length}, but got ${row.length}")
      }

      // 收集该行中值为 1 的列对应的标签
      val buffer = mutable.ArrayBuffer[T]()
      for (j <- row.indices) {
        if (row(j) == 1) {
          buffer += cls(j)
        }
      }
      buffer.toArray
    }.toArray
  }

  private def checkFitted(): Unit = {
    if (_classes.isEmpty || _labelToIndex.isEmpty) {
      throw new IllegalStateException("MultiLabelBinarizer is not fitted yet.")
    }
  }
}

/**
 * 工具类：用于处理 MultiLabelBinarizer 的序列化
 */
object MultiLabelBinarizerUtils {

  /**
   * 保存模型到磁盘
   */
  def saveModel[T](model: MultiLabelBinarizer[T], filePath: String): Unit = {
    val file = new File(filePath)
    if (file.getParentFile != null) file.getParentFile.mkdirs()

    val fos = new FileOutputStream(file)
    val oos = new ObjectOutputStream(fos)
    try {
      oos.writeObject(model)
      println(s"✅ MultiLabelBinarizer 模型已保存至: $filePath")
    } finally {
      oos.close()
      fos.close()
    }
  }

  /**
   * 加载模型从磁盘
   */
  def loadModel[T](filePath: String): MultiLabelBinarizer[T] = {
    val fis = new FileInputStream(filePath)
    val ois = new ObjectInputStream(fis)
    try {
      val model = ois.readObject().asInstanceOf[MultiLabelBinarizer[T]]
      println(s"✅ MultiLabelBinarizer 模型已从 $filePath 加载")
      model
    } catch {
      case e: Exception =>
        throw new IOException(s"Failed to load model from $filePath", e)
    } finally {
      ois.close()
      fis.close()
    }
  }
}

// ==========================================
// 测试与演示代码 (Main)
// ==========================================
@main def demoMLB(): Unit = {
  println("--- 1. 初始化与训练 (Fit) ---")
  // 模拟电影分类数据：每个电影可能有多个标签
  val trainData = Seq(
    Seq("sci-fi", "thriller"),
    Seq("comedy"),
    Seq("action", "thriller", "comedy"),
    Seq("sci-fi", "action")
  )

  val mlb = new MultiLabelBinarizer[String]()
  mlb.fit(trainData)

  // 打印所有识别出的类 (按字母序排序)
  println(s"Classes: ${mlb.classes.mkString(", ")}")
  // 预期: action, comedy, sci-fi, thriller

  println("\n--- 2. 转换 (Transform) ---")
  val encodedMatrix = mlb.transform(trainData)

  // 打印矩阵
  println("Encoded Matrix:")
  // 打印表头
  println(mlb.classes.mkString("\t"))
  encodedMatrix.foreach { row =>
    println(row.mkString("\t"))
  }

  println("\n--- 3. 序列化 (保存模型) ---")
  val modelPath = "./models/mlb_model.bin"
  MultiLabelBinarizerUtils.saveModel(mlb, modelPath)

  println("\n--- 4. 反序列化 (加载模型) 并预测新数据 ---")
  val loadedMlb = MultiLabelBinarizerUtils.loadModel[String](modelPath)

  // 测试新数据，包含已知标签和未知标签 ("romance" 是未知的)
  val newData = Seq(
    Seq("sci-fi", "romance"),
    Seq("comedy", "action")
  )

  val newEncoded = loadedMlb.transform(newData)
  println("New Data Encoded (Note: 'romance' is ignored):")
  println(loadedMlb.classes.mkString("\t"))
  newEncoded.foreach(row => println(row.mkString("\t")))

  println("\n--- 5. 逆向转换 (Inverse Transform) ---")
  // 将刚才预测的矩阵转回标签
  val restoredLabels = loadedMlb.inverse_transform(newEncoded)
  println("Restored Labels:")
  restoredLabels.foreach { labels =>
    println(s"[${labels.mkString(", ")}]")
  }
}