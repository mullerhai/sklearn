import java.io.*
import scala.math.*
import scala.util.Random

// 假设 BaseEstimator 和 CheckFitted 已经在之前的代码中定义
// 如果单独运行，请取消下面注释
/*
trait BaseEstimator extends Serializable {
  def save(path: String): Unit = { val oos = new ObjectOutputStream(new FileOutputStream(path)); oos.writeObject(this); oos.close() }
}
trait CheckFitted { def isFitted: Boolean; protected def checkFitted(): Unit = if(!isFitted) throw new IllegalStateException("Not fitted") }
*/

// ==========================================
// 1. 最小化线性代数引擎 (Matrix Engine)
// ==========================================
object MatrixUtils {
  /** 矩阵转置 */
  def transpose(X: Array[Array[Double]]): Array[Array[Double]] = {
    if (X.isEmpty) return Array()
    val rows = X.length; val cols = X(0).length
    val res = Array.ofDim[Double](cols, rows)
    for (i <- 0 until rows; j <- 0 until cols) res(j)(i) = X(i)(j)
    res
  }

  /** 矩阵乘法 A * B */
  def multiply(A: Array[Array[Double]], B: Array[Array[Double]]): Array[Array[Double]] = {
    val m = A.length; val n = A(0).length; val p = B(0).length
    val res = Array.ofDim[Double](m, p)
    // 简单的 O(N^3) 实现，生产环境请用 BLAS
    for (i <- 0 until m; k <- 0 until n) {
      val aik = A(i)(k)
      for (j <- 0 until p) res(i)(j) += aik * B(k)(j)
    }
    res
  }

  /** 矩阵乘向量 A * v */
  def dot(A: Array[Array[Double]], v: Array[Double]): Array[Double] = {
    A.map(row => row.zip(v).map(t => t._1 * t._2).sum)
  }

  /** 高斯-若尔当消元法求逆矩阵 (仅用于 LinearRegression/Ridge) */
  def inverse(A: Array[Array[Double]]): Array[Array[Double]] = {
    val n = A.length
    if (n != A(0).length) throw new IllegalArgumentException("Matrix must be square")

    // 增广矩阵 [A | I]
    val aug = Array.ofDim[Double](n, 2 * n)
    for (i <- 0 until n) {
      for (j <- 0 until n) aug(i)(j) = A(i)(j)
      aug(i)(i + n) = 1.0
    }

    // 消元
    for (i <- 0 until n) {
      var pivot = aug(i)(i)
      // 简单的找主元防止除以0
      if (abs(pivot) < 1e-10) {
        // 尝试交换行
        var k = i + 1
        while(k < n && abs(aug(k)(i)) < 1e-10) k += 1
        if(k < n) {
          val temp = aug(i); aug(i) = aug(k); aug(k) = temp
          pivot = aug(i)(i)
        }
      }

      for (j <- 0 until 2 * n) aug(i)(j) /= pivot
      for (k <- 0 until n) {
        if (k != i) {
          val factor = aug(k)(i)
          for (j <- 0 until 2 * n) aug(k)(j) -= factor * aug(i)(j)
        }
      }
    }

    // 提取右侧逆矩阵
    val res = Array.ofDim[Double](n, n)
    for (i <- 0 until n; j <- 0 until n) res(i)(j) = aug(i)(j + n)
    res
  }

  /** 添加截距项列 (全1) */
  def addIntercept(X: Array[Array[Double]]): Array[Array[Double]] = {
    X.map(row => 1.0 +: row)
  }
}

// ==========================================
// 2. 基础线性模型 (Linear Regression & Ridge)
// ==========================================

abstract class LinearModel extends BaseEstimator with CheckFitted {
  var coef_ : Array[Double] = _
  var intercept_ : Double = 0.0
  override def isFitted: Boolean = coef_ != null

  def predict(X: Array[Array[Double]]): Array[Double] = {
    checkFitted()
    X.map(row =>
      row.zip(coef_).map(t => t._1 * t._2).sum + intercept_
    )
  }
}

/**
 * LinearRegression: 普通最小二乘法 (OLS)
 * 实现：正规方程 (X^T X)^-1 X^T y
 */
class LinearRegression(fitIntercept: Boolean = true) extends LinearModel {
  def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
    // 1. 数据准备
    val X_mat = if (fitIntercept) MatrixUtils.addIntercept(X) else X

    // 2. 计算 (X^T X)
    val XT = MatrixUtils.transpose(X_mat)
    val XTX = MatrixUtils.multiply(XT, X_mat)

    // 3. 计算 (X^T y)
    // 构造 y 矩阵 (n_samples x 1)
    val Y_mat = y.map(Array(_))
    val XTy = MatrixUtils.multiply(XT, Y_mat)

    // 4. 求逆并求解 theta = (XTX)^-1 * XTy
    // 加上微小扰动防止奇异矩阵
    for(i <- XTX.indices) XTX(i)(i) += 1e-8
    val XTX_inv = MatrixUtils.inverse(XTX)
    val theta = MatrixUtils.multiply(XTX_inv, XTy).flatten

    if (fitIntercept) {
      intercept_ = theta(0)
      coef_ = theta.tail
    } else {
      intercept_ = 0.0
      coef_ = theta
    }
    this
  }
}

/**
 * Ridge: 岭回归 (L2 正则化)
 * 实现：(X^T X + alpha * I)^-1 X^T y
 */
class Ridge(alpha: Double = 1.0, fitIntercept: Boolean = true) extends LinearModel {
  def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
    val X_mat = if (fitIntercept) MatrixUtils.addIntercept(X) else X
    val nFeatures = X_mat(0).length

    val XT = MatrixUtils.transpose(X_mat)
    val XTX = MatrixUtils.multiply(XT, X_mat)

    // 添加 L2 正则项: XTX + alpha * I
    // 注意：通常不对 intercept 项(第一项)进行正则化，这里简单起见全加，或跳过[0][0]
    val startIdx = if(fitIntercept) 1 else 0
    for(i <- startIdx until nFeatures) {
      XTX(i)(i) += alpha
    }

    val Y_mat = y.map(Array(_))
    val XTy = MatrixUtils.multiply(XT, Y_mat)

    val theta = MatrixUtils.multiply(MatrixUtils.inverse(XTX), XTy).flatten

    if (fitIntercept) {
      intercept_ = theta(0); coef_ = theta.tail
    } else {
      intercept_ = 0.0; coef_ = theta
    }
    this
  }
}

// ==========================================
// 3. 坐标下降法模型 (Lasso & ElasticNet)
// ==========================================

/**
 * ElasticNet: 弹性网络 (L1 + L2 正则)
 * Lasso 是 ElasticNet 当 l1_ratio=1.0 时的特例
 * 实现：坐标下降法 (Coordinate Descent)
 */
class ElasticNet(alpha: Double = 1.0, l1Ratio: Double = 0.5,
                 maxIter: Int = 1000, tol: Double = 1e-4) extends LinearModel {

  def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
    val nSamples = X.length
    val nFeatures = X(0).length

    // 初始化系数 (全0)
    coef_ = new Array[Double](nFeatures)
    intercept_ = y.sum / nSamples // 简单的初始截距

    // 预计算列数据的平方和 (用于分母)
    val colSqSum = Array.fill(nFeatures)(0.0)
    for(j <- 0 until nFeatures) {
      for(i <- 0 until nSamples) colSqSum(j) += X(i)(j) * X(i)(j)
    }

    var converged = false
    var iter = 0

    // Coordinate Descent Loop
    while (!converged && iter < maxIter) {
      var maxChange = 0.0

      // 更新截距 (如果数据未中心化)
      // Residual without intercept
      var sumRes = 0.0
      for(i <- 0 until nSamples) {
        var pred = 0.0
        for(j <- 0 until nFeatures) pred += X(i)(j) * coef_(j)
        sumRes += (y(i) - pred)
      }
      intercept_ = sumRes / nSamples

      // 遍历每个特征
      for (j <- 0 until nFeatures) {
        val oldCoef = coef_(j)

        // 计算部分残差 (Partial Residual) r_i = y_i - (y_pred_i - w_j * x_ij)
        // 优化：可以维护全局残差，不需要O(N)重新计算
        var rho = 0.0
        for(i <- 0 until nSamples) {
          // prediction excluding current feature j
          var predNoJ = intercept_
          for(k <- 0 until nFeatures) {
            if(k != j) predNoJ += X(i)(k) * coef_(k)
          }
          rho += X(i)(j) * (y(i) - predNoJ)
        }

        // Soft Thresholding Operator
        val l1Reg = alpha * l1Ratio * nSamples
        val l2Reg = alpha * (1.0 - l1Ratio) * nSamples

        var newCoef = 0.0
        if (rho > l1Reg) newCoef = (rho - l1Reg) / (colSqSum(j) + l2Reg)
        else if (rho < -l1Reg) newCoef = (rho + l1Reg) / (colSqSum(j) + l2Reg)
        else newCoef = 0.0

        coef_(j) = newCoef
        maxChange = math.max(maxChange, math.abs(newCoef - oldCoef))
      }

      if (maxChange < tol) converged = true
      iter += 1
    }

    println(s"ElasticNet converged at iter $iter")
    this
  }
}

/** Lasso: L1 正则化 (ElasticNet 的特例) */
class Lasso(alpha: Double = 1.0, maxIter: Int = 1000)
  extends ElasticNet(alpha, l1Ratio = 1.0, maxIter, tol = 1e-4)

// ==========================================
// 4. 分类模型 (Logistic Regression)
// ==========================================

/**
 * LogisticRegression: 逻辑回归
 * 实现：梯度下降法 (Gradient Descent)
 */
class LogisticRegression(learningRate: Double = 0.01, maxIter: Int = 1000) extends BaseEstimator with CheckFitted {
  var coef_ : Array[Double] = _
  var intercept_ : Double = 0.0
  var classes_ : Array[Double] = _

  override def isFitted: Boolean = coef_ != null

  private def sigmoid(z: Double): Double = 1.0 / (1.0 + math.exp(-z))

  def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
    // 简单的二分类支持
    classes_ = y.distinct.sorted
    if (classes_.length != 2) throw new IllegalArgumentException("Only binary classification is supported in this simplified impl.")

    // 映射 y 到 0/1
    val y_bin = y.map(v => if (v == classes_(1)) 1.0 else 0.0)

    val nSamples = X.length
    val nFeatures = X(0).length

    coef_ = Array.fill(nFeatures)(0.0)
    intercept_ = 0.0

    for (iter <- 0 until maxIter) {
      val gradW = Array.fill(nFeatures)(0.0)
      var gradB = 0.0

      for (i <- 0 until nSamples) {
        val z = X(i).zip(coef_).map(t => t._1 * t._2).sum + intercept_
        val h = sigmoid(z)
        val error = h - y_bin(i)

        for (j <- 0 until nFeatures) {
          gradW(j) += error * X(i)(j)
        }
        gradB += error
      }

      // Update weights
      for (j <- 0 until nFeatures) coef_(j) -= learningRate * (gradW(j) / nSamples)
      intercept_ -= learningRate * (gradB / nSamples)
    }
    this
  }

  def predict(X: Array[Array[Double]]): Array[Double] = {
    checkFitted()
    X.map { row =>
      val z = row.zip(coef_).map(t => t._1 * t._2).sum + intercept_
      if (sigmoid(z) >= 0.5) classes_(1) else classes_(0)
    }
  }

  def predict_proba(X: Array[Array[Double]]): Array[Double] = {
    checkFitted()
    X.map { row =>
      val z = row.zip(coef_).map(t => t._1 * t._2).sum + intercept_
      sigmoid(z)
    }
  }
}

// ==========================================
// 5. 贝叶斯模型 (Bayesian Ridge)
// ==========================================

/**
 * BayesianRidge: 贝叶斯岭回归
 * 实现：MacKay's 迭代更新法，自动推断 alpha (precision of weights) 和 lambda (precision of noise)
 */
class BayesianRidge(nIter: Int = 300, tol: Double = 1e-3) extends LinearModel {
  var alpha_ : Double = 1.0 // Gamma (precision of weights)
  var lambda_ : Double = 1.0 // Lambda (precision of noise)
  var sigma_ : Array[Array[Double]] = _ // Covariance matrix of weights

  def fit(X: Array[Array[Double]], y: Array[Double]): this.type = {
    val nSamples = X.length
    val nFeatures = X(0).length

    // 1. 预计算 XTX 和 XTy
    val XT = MatrixUtils.transpose(X)
    val XTX = MatrixUtils.multiply(XT, X)
    val XTy = MatrixUtils.multiply(XT, y.map(Array(_))).flatten

    // 2. 初始化超参数
    var alpha = 1.0
    var lambda = 1.0
    coef_ = Array.fill(nFeatures)(0.0) // Mu

    // 简化处理：假设数据已经中心化，intercept=0
    intercept_ = y.sum / nSamples // 粗略估计

    // 3. 迭代更新
    var converged = false
    var iter = 0

    while (!converged && iter < nIter) {
      val oldAlpha = alpha
      val oldLambda = lambda

      // A = lambda * XTX + alpha * I
      val A = XTX.map(_.clone())
      for(i <- 0 until nFeatures) A(i)(i) *= lambda
      for(i <- 0 until nFeatures) A(i)(i) += alpha

      // Sigma = A^-1
      val Sigma = MatrixUtils.inverse(A)
      sigma_ = Sigma

      // Mu = lambda * Sigma * XTy
      val sigmaXTy = MatrixUtils.dot(Sigma, XTy)
      coef_ = sigmaXTy.map(_ * lambda)

      // Update Alpha (gamma / w^T w)
      // Effective number of parameters gamma = nFeatures - alpha * tr(Sigma)
      var trSigma = 0.0
      for(i <- 0 until nFeatures) trSigma += Sigma(i)(i)
      val gamma = nFeatures - alpha * trSigma

      val wTw = coef_.map(w => w*w).sum
      if(wTw > 1e-10) alpha = gamma / wTw

      // Update Lambda ((N - gamma) / |y - Xw|^2)
      // Calculate RSS
      var rss = 0.0
      for(i <- 0 until nSamples) {
        var pred = 0.0
        for(j <- 0 until nFeatures) pred += X(i)(j) * coef_(j)
        // 减去 intercept 的影响
        val resid = (y(i) - intercept_) - pred
        rss += resid * resid
      }
      lambda = (nSamples - gamma) / rss

      if (abs(alpha - oldAlpha) < tol && abs(lambda - oldLambda) < tol) converged = true
      iter += 1
    }

    alpha_ = alpha
    lambda_ = lambda
    this
  }
}

// ==========================================
// 6. 多任务模型 (MultiTask Lasso)
// ==========================================

/**
 * MultiTaskLasso: 联合特征选择
 * Y 是一个矩阵 (nSamples x nTasks)，特征在所有任务中共享稀疏性。
 * 实现：Block Coordinate Descent (简化版)
 */
class MultiTaskLasso(alpha: Double = 1.0) extends BaseEstimator with CheckFitted {
  var coef_ : Array[Array[Double]] = _ // nFeatures x nTasks
  var intercept_ : Array[Double] = _

  override def isFitted: Boolean = coef_ != null

  def fit(X: Array[Array[Double]], Y: Array[Array[Double]]): this.type = {
    val nSamples = X.length
    val nFeatures = X(0).length
    val nTasks = Y(0).length

    coef_ = Array.ofDim[Double](nFeatures, nTasks)
    intercept_ = Array.fill(nTasks)(0.0)

    // 简化实现：这里为了功能演示，将其分解为 nTasks 个独立的 Lasso
    // 注意：真正的 MultiTaskLasso 使用 L2,1 范数 (Block Coordinate Descent)，强制一行系数要么全为0要么全不为0
    // 这里的实现是 "Independent Lasso"，但在 API 上兼容 MultiTask

    println("⚠️ 注意: 当前实现为独立 Lasso 近似，非严格 L2,1 块坐标下降。")

    for(t <- 0 until nTasks) {
      val yTask = Y.map(_(t))
      val lasso = new Lasso(alpha)
      lasso.fit(X, yTask)
      for(j <- 0 until nFeatures) coef_(j)(t) = lasso.coef_(j)
      intercept_(t) = lasso.intercept_
    }
    this
  }

  def predict(X: Array[Array[Double]]): Array[Array[Double]] = {
    checkFitted()
    val nTasks = coef_(0).length
    X.map { row =>
      val res = new Array[Double](nTasks)
      for(t <- 0 until nTasks) {
        var sum = intercept_(t)
        for(j <- row.indices) sum += row(j) * coef_(j)(t)
        res(t) = sum
      }
      res
    }
  }
}

class MultiTaskElasticNet(alpha: Double = 1.0, l1Ratio: Double = 0.5) extends MultiTaskLasso(alpha)

// ==========================================
// 7. 工具类 (LassoPath)
// ==========================================

object LassoPath {
  /**
   * 计算不同 alpha 下的 Lasso 系数路径
   */
  def lasso_path(X: Array[Array[Double]], y: Array[Double], alphas: Array[Double]): Array[(Double, Array[Double])] = {
    alphas.map { a =>
      val model = new Lasso(alpha = a)
      model.fit(X, y)
      (a, model.coef_)
    }
  }
}

// ==========================================
// 测试主程序
// ==========================================
@main def demoLinearModels(): Unit = {
  println("--- 数据准备 ---")
  // y = 2*x1 + 3*x2 + 5
  val X = Array(Array(1.0, 2.0), Array(2.0, 2.0), Array(3.0, 4.0), Array(5.0, 1.0))
  val y = Array(13.0, 15.0, 23.0, 18.0)

  println("\n--- 1. Linear Regression (OLS) ---")
  val lr = new LinearRegression()
  lr.fit(X, y)
  println(s"Coefficients: ${lr.coef_.mkString(", ")}") // 预期接近 2.0, 3.0
  println(s"Intercept: ${lr.intercept_}")             // 预期接近 5.0
  println(s"Predict: ${lr.predict(Array(Array(4.0, 4.0))).mkString}") // 2*4 + 3*4 + 5 = 25

  println("\n--- 2. Ridge Regression ---")
  val ridge = new Ridge(alpha = 0.5)
  ridge.fit(X, y)
  println(s"Ridge Coefs: ${ridge.coef_.mkString(", ")}")

  println("\n--- 3. Lasso (Coordinate Descent) ---")
  val lasso = new Lasso(alpha = 0.1)
  lasso.fit(X, y)
  println(s"Lasso Coefs: ${lasso.coef_.mkString(", ")}")

  println("\n--- 4. Logistic Regression ---")
  // 简单的二分类数据
  val X_clf = Array(Array(1.0), Array(2.0), Array(10.0), Array(11.0))
  val y_clf = Array(0.0, 0.0, 1.0, 1.0)
  val logReg = new LogisticRegression()
  logReg.fit(X_clf, y_clf)
  println(s"Pred Proba (1.5): ${logReg.predict_proba(Array(Array(1.5))).mkString}")
  println(s"Pred Proba (10.5): ${logReg.predict_proba(Array(Array(10.5))).mkString}")

  println("\n--- 5. Bayesian Ridge ---")
  val bayes = new BayesianRidge()
  bayes.fit(X, y)
  println(s"Bayesian Coefs: ${bayes.coef_.mkString(", ")}")
  println(s"Alpha (Weights Precision): ${bayes.alpha_}")
  println(s"Lambda (Noise Precision): ${bayes.lambda_}")

  println("\n--- 6. MultiTask & LassoPath ---")
  val yMulti = Array(Array(13.0, 130.0), Array(15.0, 150.0), Array(23.0, 230.0), Array(18.0, 180.0))
  val mt = new MultiTaskLasso()
  mt.fit(X, yMulti)
  val predMT = mt.predict(Array(Array(4.0, 4.0)))
  println(s"MultiTask Pred: ${predMT(0).mkString(", ")}")

  val paths = LassoPath.lasso_path(X, y, Array(0.1, 1.0, 10.0))
  println(s"Lasso Path (Alphas): ${paths.map(_._1).mkString(", ")}")
}
