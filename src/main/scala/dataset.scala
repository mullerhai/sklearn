import java.io.*
import java.net.URL
import java.nio.file.{Files, Paths, StandardCopyOption}
import java.util.zip.GZIPInputStream
import scala.collection.mutable.ArrayBuffer
import scala.io.Source
import scala.util.Random

// ==========================================
// 1. 数据集结构定义
// ==========================================
case class Bunch(
                  data: Array[Array[Double]],
                  target: Array[Double],
                  featureNames: Array[String] = Array(),
                  targetNames: Array[String] = Array(),
                  descr: String = ""
                )

object DatasetUtils {
  /**
   * 解码简单的 CSV 字符串
   */
  def loadCsvFromString(csv: String, nFeatures: Int, hasHeader: Boolean = true): Bunch = {
    val lines = csv.trim.split("\n")
    val startIdx = if (hasHeader) 1 else 0
    val validLines = lines.slice(startIdx, lines.length).filter(_.nonEmpty)

    val dataBuffer = ArrayBuffer[Array[Double]]()
    val targetBuffer = ArrayBuffer[Double]()

    for (line <- validLines) {
      val parts = line.split(",").map(_.trim.toDouble)
      // 假设最后一列是 target
      dataBuffer += parts.take(nFeatures)
      targetBuffer += parts.last
    }

    Bunch(dataBuffer.toArray, targetBuffer.toArray)
  }

  /**
   * 下载文件工具
   */
  def downloadFile(url: String, destPath: String): Unit = {
    val file = new File(destPath)
    if (!file.exists()) {
      println(s"Downloading $url to $destPath ...")
      if (file.getParentFile != null) file.getParentFile.mkdirs()
      val website = new URL(url)
      val in = website.openStream()
      try {
        Files.copy(in, Paths.get(destPath), StandardCopyOption.REPLACE_EXISTING)
      } finally {
        in.close()
      }
      println("Download complete.")
    } else {
      println(s"File $destPath already exists.")
    }
  }
}

// ==========================================
// 2. 内置数据集 (LoadIris, Boston, etc.)
// ==========================================

object SklearnDatasets {

  /**
   * 加载 Iris 数据集 (150 samples, 4 features, 3 classes)
   * 由于数据量很小，直接内嵌字符串
   */
  def loadIris(): Bunch = {
    // 简化的 Iris 数据片段 (为了演示，只放部分数据。真实场景应放完整 CSV)
    // 格式: sepal_len, sepal_wid, petal_len, petal_wid, class
    val rawData = """
                    |5.1,3.5,1.4,0.2,0
                    |4.9,3.0,1.4,0.2,0
                    |7.0,3.2,4.7,1.4,1
                    |6.4,3.2,4.5,1.5,1
                    |6.3,3.3,6.0,2.5,2
                    |5.8,2.7,5.1,1.9,2
    """.stripMargin

    // 注意：生产代码这里应该包含完整的 150 行数据
    println("⚠️ 警告: LoadIris 仅包含演示用的 6 条数据。")
    DatasetUtils.loadCsvFromString(rawData, nFeatures = 4, hasHeader = false)
      .copy(featureNames = Array("sepal length", "sepal width", "petal length", "petal width"),
        targetNames = Array("setosa", "versicolor", "virginica"))
  }

  /**
   * 加载波士顿房价数据集 (LoadBoston)
   * 13 features, Regression target
   */
  def loadBoston(): Bunch = {
    // 同样，这里仅做 API 演示
    println("⚠️ 警告: LoadBoston 仅包含演示用的少量数据。")
    val rawData = """
                    |0.00632,18.00,2.310,0,0.5380,6.5750,65.20,4.0900,1,296.0,15.30,396.90,4.98,24.00
                    |0.02731,0.00,7.070,0,0.4690,6.4210,78.90,4.9671,2,242.0,17.80,396.90,9.14,21.60
                    |0.02729,0.00,7.070,0,0.4690,7.1850,61.10,4.9671,2,242.0,17.80,392.83,4.03,34.70
    """.stripMargin
    DatasetUtils.loadCsvFromString(rawData, nFeatures = 13, hasHeader = false)
  }

  def loadDiabetes(): Bunch = {
    println("⚠️ 警告: LoadDiabetes 为空实现演示。")
    Bunch(Array(), Array())
  }

  def loadBreastCancer(): Bunch = {
    println("⚠️ 警告: LoadBreastCancer 为空实现演示。")
    Bunch(Array(), Array())
  }

  // 自定义数据集 (Andrew Ng 课程常见)
  def loadExamScore(): Bunch = {
    // 2 features (score1, score2), 1 target (admitted?)
    val raw = "34.623660,78.024693,0\n30.286711,43.894998,0\n35.847409,72.902198,0\n60.182599,86.308552,1\n79.032736,75.344376,1"
    DatasetUtils.loadCsvFromString(raw, nFeatures = 2, hasHeader = false)
  }

  def loadMicroChipTest(): Bunch = {
    // 2 features, 1 target (QC pass?)
    val raw = "0.051267,0.69956,1\n-0.092742,0.68494,1\n-0.21371,0.69225,1\n-0.375,0.50219,1\n-0.51325,0.46564,1"
    DatasetUtils.loadCsvFromString(raw, nFeatures = 2, hasHeader = false)
  }
}

// ==========================================
// 3. 大型数据集加载器 (MNIST)
// ==========================================

object MnistLoader {
  // MNIST 文件结构常量
  private val TEST_IMAGES_URL = "http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz"
  private val TEST_LABELS_URL = "http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz"
  private val TRAIN_IMAGES_URL = "http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz"
  private val TRAIN_LABELS_URL = "http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz"

  private val BASE_DIR = "./data/mnist"

  /**
   * 加载 MNIST 数据
   * @param kind "train" or "t10k" (test)
   */
  def loadMnist(kind: String = "train"): Bunch = {
    val imgUrl = if(kind == "train") TRAIN_IMAGES_URL else TEST_IMAGES_URL
    val lblUrl = if(kind == "train") TRAIN_LABELS_URL else TEST_LABELS_URL
    val imgPath = s"$BASE_DIR/$kind-images-idx3-ubyte.gz"
    val lblPath = s"$BASE_DIR/$kind-labels-idx1-ubyte.gz"

    // 1. 下载
    DatasetUtils.downloadFile(imgUrl, imgPath)
    DatasetUtils.downloadFile(lblUrl, lblPath)

    // 2. 解析
    val images = readImages(imgPath)
    val labels = readLabels(lblPath)

    Bunch(images, labels)
  }

  /** * 加载 MNIST 预训练权重 (模拟) 
   * 实际场景通常是从 .pth 或 .h5 加载，这里模拟从二进制文件加载矩阵
   */
  def loadMnistWeights(path: String): Array[Array[Double]] = {
    // 模拟加载逻辑
    if(!new File(path).exists()) {
      println(s"Weights file $path not found. Returning random initialization.")
      val rnd = new Random(42)
      Array.fill(784)(Array.fill(10)(rnd.nextGaussian() * 0.01))
    } else {
      // 真实读取逻辑 (假设是简单的 ObjectStream)
      try {
        val ois = new ObjectInputStream(new FileInputStream(path))
        val w = ois.readObject().asInstanceOf[Array[Array[Double]]]
        ois.close()
        w
      } catch {
        case e: Exception =>
          println(s"Error loading weights: $e"); Array()
      }
    }
  }

  private def readImages(path: String): Array[Array[Double]] = {
    val stream = new GZIPInputStream(new FileInputStream(path))
    val data = new DataInputStream(stream)

    val magic = data.readInt() // 2051
    val nImages = data.readInt()
    val nRows = data.readInt()
    val nCols = data.readInt()

    println(s"Parsing MNIST Images: $nImages x $nRows x $nCols")

    val dim = nRows * nCols
    val result = Array.ofDim[Double](nImages, dim)

    // 读取像素 (unsigned byte 0-255)
    for(i <- 0 until nImages) {
      for(j <- 0 until dim) {
        result(i)(j) = data.readUnsignedByte().toDouble
      }
    }
    data.close()
    result
  }

  private def readLabels(path: String): Array[Double] = {
    val stream = new GZIPInputStream(new FileInputStream(path))
    val data = new DataInputStream(stream)

    val magic = data.readInt() // 2049
    val nLabels = data.readInt()

    println(s"Parsing MNIST Labels: $nLabels")
    val result = new Array[Double](nLabels)

    for(i <- 0 until nLabels) {
      result(i) = data.readUnsignedByte().toDouble
    }
    data.close()
    result
  }
}

// ==========================================
// 4. 数据生成器 (MakeBlobs, MakeRegression)
// ==========================================

object DataGenerators {

  /**
   * MakeBlobs: 生成高斯聚类数据
   * @param nSamples 总样本数
   * @param nFeatures 特征维度
   * @param centers 中心点数量 或 指定中心坐标
   * @param clusterStd 簇的标准差
   */
  def makeBlobs(
                 nSamples: Int = 100,
                 nFeatures: Int = 2,
                 centers: Int = 3,
                 clusterStd: Double = 1.0,
                 randomState: Long = 42L
               ): Bunch = {
    val rand = new Random(randomState)

    // 1. 生成随机中心点
    val centerCoords = Array.ofDim[Double](centers, nFeatures)
    for(i <- 0 until centers; j <- 0 until nFeatures) {
      centerCoords(i)(j) = rand.nextGaussian() * 10.0 // 范围大一点
    }

    val X = Array.ofDim[Double](nSamples, nFeatures)
    val y = new Array[Double](nSamples)

    // 2. 生成点
    for(i <- 0 until nSamples) {
      val centerIdx = rand.nextInt(centers)
      y(i) = centerIdx.toDouble

      for(j <- 0 until nFeatures) {
        X(i)(j) = centerCoords(centerIdx)(j) + rand.nextGaussian() * clusterStd
      }
    }

    Bunch(X, y)
  }

  /**
   * MakeRegression: 生成回归数据
   * y = Xw + bias + noise
   */
  def makeRegression(
                      nSamples: Int = 100,
                      nFeatures: Int = 100,
                      nInformative: Int = 10, // 有效特征数
                      noise: Double = 0.0,
                      bias: Double = 0.0,
                      randomState: Long = 42L
                    ): Bunch = {
    val rand = new Random(randomState)

    // 1. 生成随机特征矩阵 X
    val X = Array.ofDim[Double](nSamples, nFeatures)
    for(i <- 0 until nSamples; j <- 0 until nFeatures) {
      X(i)(j) = rand.nextGaussian()
    }

    // 2. 生成权重 (Ground Truth)
    // 只有前 nInformative 个特征有权重，其余为 0
    val groundTruthCoef = new Array[Double](nFeatures)
    for(j <- 0 until nInformative) {
      groundTruthCoef(j) = rand.nextDouble() * 100
    }
    // Shuffle coefs if needed, skipped here for simplicity

    // 3. 生成 y
    val y = new Array[Double](nSamples)
    for(i <- 0 until nSamples) {
      var dot = 0.0
      for(j <- 0 until nFeatures) {
        dot += X(i)(j) * groundTruthCoef(j)
      }
      y(i) = dot + bias + rand.nextGaussian() * noise
    }

    Bunch(X, y)
  }
}

// ==========================================
// 测试主程序
// ==========================================
@main def demoDatasets(): Unit = {
  println("--- 1. Built-in Datasets ---")
  val iris = SklearnDatasets.loadIris()
  println(s"Iris Data Shape: ${iris.data.length} x ${iris.data(0).length}")
  println(s"Target Names: ${iris.targetNames.mkString(", ")}")

  val boston = SklearnDatasets.loadBoston()
  println(s"Boston Data Shape: ${boston.data.length} x ${boston.data(0).length}")

  println("\n--- 2. Data Generators ---")
  val blobs = DataGenerators.makeBlobs(nSamples = 50, centers = 2, nFeatures = 2)
  println(s"Blobs X: ${blobs.data.length} samples")
  println(s"Blobs y (First 10): ${blobs.target.take(10).mkString(", ")}")

  val reg = DataGenerators.makeRegression(nSamples = 100, nFeatures = 5, nInformative = 2, noise = 0.1)
  println(s"Regression y range: [${reg.target.min} to ${reg.target.max}]")

  println("\n--- 3. MNIST Loader (Requires Network) ---")
  // 为了不阻塞运行，这里注释掉下载部分，只打印逻辑
  println("To load MNIST, uncomment the following line in code:")
  // val mnist = MnistLoader.loadMnist("train")
  // println(s"MNIST Train Shape: ${mnist.data.length} x ${mnist.data(0).length}")
}