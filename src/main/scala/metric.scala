import scala.collection.mutable.ArrayBuffer
import scala.math.*

object SklearnMetrics {

  // ==========================================
  // 1. 基础分类指标 (Based on Labels)
  // ==========================================

  /**
   * Accuracy Score: 准确率
   * (TP + TN) / Total
   */
  def accuracyScore(y_true: Array[Double], y_pred: Array[Double]): Double = {
    require(y_true.length == y_pred.length, "Input arrays must have same length")
    var correct = 0
    for (i <- y_true.indices) {
      if (y_true(i) == y_pred(i)) correct += 1
    }
    correct.toDouble / y_true.length
  }

  /**
   * Confusion Matrix: 混淆矩阵
   * 返回格式: Array(Array(TN, FP), Array(FN, TP))  (针对二分类 0, 1)
   * 注意：Sklearn 的定义是 C_ij is true group i predicted as group j.
   * Row 0: Actual 0 (Neg); Row 1: Actual 1 (Pos)
   * Col 0: Pred 0 (Neg);   Col 1: Pred 1 (Pos)
   * [[TN, FP],
   * [FN, TP]]
   */
  def confusionMatrix(y_true: Array[Double], y_pred: Array[Double], labels: Array[Double] = Array(0.0, 1.0)): Array[Array[Int]] = {
    require(y_true.length == y_pred.length)
    val nLabels = labels.length
    // Map label value to index (0 to nLabels-1)
    val labelMap = labels.zipWithIndex.toMap
    val matrix = Array.ofDim[Int](nLabels, nLabels)

    for (i <- y_true.indices) {
      val r = labelMap.getOrElse(y_true(i), -1)
      val c = labelMap.getOrElse(y_pred(i), -1)
      if (r != -1 && c != -1) {
        matrix(r)(c) += 1
      }
    }
    matrix
  }

  /**
   * Precision, Recall, F-Score, Support (基础计算函数)
   * 仅支持二分类 (posLabel=1.0)
   */
  def precisionRecallFScoreSupport(y_true: Array[Double], y_pred: Array[Double], beta: Double = 1.0, posLabel: Double = 1.0): (Double, Double, Double, Int) = {
    // 1. 计算 TP, FP, FN
    var tp = 0; var fp = 0; var fn = 0; var support = 0

    for (i <- y_true.indices) {
      val truth = y_true(i)
      val pred = y_pred(i)

      if (truth == posLabel) {
        support += 1
        if (pred == posLabel) tp += 1 else fn += 1
      } else {
        if (pred == posLabel) fp += 1
      }
    }

    // 2. 计算指标
    val precision = if (tp + fp == 0) 0.0 else tp.toDouble / (tp + fp)
    val recall = if (tp + fn == 0) 0.0 else tp.toDouble / (tp + fn)

    val beta2 = beta * beta
    val fScore = if (precision + recall == 0) 0.0
    else (1 + beta2) * (precision * recall) / (beta2 * precision + recall)

    (precision, recall, fScore, support)
  }

  // 快捷包装函数
  def precisionScore(y_true: Array[Double], y_pred: Array[Double]): Double =
    precisionRecallFScoreSupport(y_true, y_pred)._1

  def recallScore(y_true: Array[Double], y_pred: Array[Double]): Double =
    precisionRecallFScoreSupport(y_true, y_pred)._2

  def f1Score(y_true: Array[Double], y_pred: Array[Double]): Double =
    precisionRecallFScoreSupport(y_true, y_pred, beta = 1.0)._3

  def fBetaScore(y_true: Array[Double], y_pred: Array[Double], beta: Double): Double =
    precisionRecallFScoreSupport(y_true, y_pred, beta = beta)._3

  // ==========================================
  // 2. 曲线与排序指标 (Curves & AUC)
  // ==========================================

  /**
   * ROC Curve: 接收真实标签和预测概率 (y_score)
   * 返回: (fprs, tprs, thresholds)
   * 逻辑：按分数排序，动态调整阈值计算 TPR/FPR
   */
  def rocCurve(y_true: Array[Double], y_score: Array[Double], posLabel: Double = 1.0): (Array[Double], Array[Double], Array[Double]) = {
    require(y_true.length == y_score.length)

    // 1. 组合并排序 (Score Descending)
    case class Pair(score: Double, label: Double)
    val sorted = y_true.zip(y_score).map(p => Pair(p._2, p._1)).sortBy(-_.score)

    // 2. 统计正负样本总数
    val nPos = y_true.count(_ == posLabel)
    val nNeg = y_true.length - nPos

    if (nPos == 0 || nNeg == 0) {
      // 异常情况处理：如果只有一类，无法计算 ROC
      return (Array(0.0, 1.0), Array(0.0, 1.0), Array(1.0, 0.0))
    }

    val fprs = ArrayBuffer[Double](0.0)
    val tprs = ArrayBuffer[Double](0.0)
    val thresholds = ArrayBuffer[Double](Double.PositiveInfinity)

    var tp = 0.0
    var fp = 0.0

    // 3. 遍历所有可能的截断点
    // 这里的逻辑是：阈值从 inf 降到 min_score，每经过一个样本，决定它是 TP 还是 FP
    var i = 0
    while (i < sorted.length) {
      // 处理分数相同的样本（必须作为一个批次处理，否则会导致曲线阶梯错误）
      var continue = true
      while (continue) {
        if (sorted(i).label == posLabel) tp += 1 else fp += 1

        if (i < sorted.length - 1 && abs(sorted(i).score - sorted(i+1).score) < 1e-9) {
          i += 1 // 下一个样本分数相同，继续累加 TP/FP，暂不记录点
        } else {
          continue = false
        }
      }

      fprs += fp / nNeg
      tprs += tp / nPos
      thresholds += sorted(i).score
      i += 1
    }

    (fprs.toArray, tprs.toArray, thresholds.toArray)
  }

  /**
   * AUC (Area Under Curve) using Trapezoidal Rule
   * 计算 ROC 曲线或 PR 曲线下的面积
   */
  def auc(x: Array[Double], y: Array[Double]): Double = {
    require(x.length == y.length)
    if (x.length < 2) return 0.0

    // 确保 x 是排序的（通常 roc_curve 返回的就是排序的）
    // 梯形法则: sum((x_{i+1} - x_i) * (y_{i+1} + y_i) / 2)
    var area = 0.0
    for (i <- 0 until x.length - 1) {
      val h = x(i+1) - x(i)
      val avgY = (y(i) + y(i+1)) / 2.0
      area += h * avgY
    }
    area // 如果 x 是降序，结果可能为负，取 abs；通常 fpr 是升序 0->1
  }

  /**
   * ROC AUC Score: 直接从数据计算 AUC
   */
  def rocAucScore(y_true: Array[Double], y_score: Array[Double]): Double = {
    val (fpr, tpr, _) = rocCurve(y_true, y_score)
    auc(fpr, tpr)
  }

  /**
   * Precision-Recall Curve
   * 返回: (precisions, recalls, thresholds)
   * 注意：PR Curve 的 Precision 在最后通常被定义为 1.0 (当 Recall=0)
   */
  def precisionRecallCurve(y_true: Array[Double], y_score: Array[Double], posLabel: Double = 1.0): (Array[Double], Array[Double], Array[Double]) = {
    val sorted = y_true.zip(y_score).map(p => (p._2, p._1)).sortBy(-_._1) // Sort by score desc

    val nPos = y_true.count(_ == posLabel)

    val precisions = ArrayBuffer[Double]()
    val recalls = ArrayBuffer[Double]()
    val thresholds = ArrayBuffer[Double]()

    var tp = 0.0
    var fp = 0.0
    var i = 0

    // 类似 ROC 的遍历逻辑
    while (i < sorted.length) {
      var continue = true
      while (continue) {
        if (sorted(i)._2 == posLabel) tp += 1 else fp += 1

        if (i < sorted.length - 1 && abs(sorted(i)._1 - sorted(i+1)._1) < 1e-9) {
          i += 1
        } else {
          continue = false
        }
      }

      val p = tp / (tp + fp)
      val r = tp / nPos
      precisions += p
      recalls += r
      thresholds += sorted(i)._1
      i += 1
    }

    // Sklearn 标准：追加最后一个点 (Precision=1, Recall=0)
    precisions += 1.0
    recalls += 0.0

    (precisions.toArray, recalls.toArray, thresholds.toArray)
  }

  /**
   * Average Precision Score (AP)
   * 计算 PR 曲线下的加权面积
   * AP = sum((R_n - R_{n-1}) * P_n)
   */
  def averagePrecisionScore(y_true: Array[Double], y_score: Array[Double]): Double = {
    val (precisions, recalls, _) = precisionRecallCurve(y_true, y_score)

    var ap = 0.0
    // 注意：recalls 是从 (TP_1...TP_N) 逐步生成的。Sklearn 返回的 arrays 顺序通常是 threshold 升序或降序
    // 我们的 precisionRecallCurve 是按 threshold 降序生成的 (Recall 从小变大? 不，Sort by Score Desc -> TP 增加 -> Recall 增加)
    // 所以 recalls 数组是从低 Recall 到 高 Recall ? 
    // 让我们理一下：Score很高 -> TP很少 -> Recall很低。Score降低 -> TP增加 -> Recall增加。
    // 所以我们的数组是 Recall 递增的 (除了最后追加的那个 0.0)。
    // 为了积分，我们需要反转一下或者小心处理索引

    // 简单起见，使用梯形积分近似 AUC(PR)，或者使用 Sklearn 的矩形法 sum((R_i - R_{i-1}) * P_i)
    // 这里使用矩形法 (Right Riemann sum style for AP)

    for (i <- 0 until precisions.length - 1) {
      // i 是当前点，i+1 是上一个阈值的点（因为我们最后追加了 Recall=0）
      // 我们的数组生成顺序：Recall 逐步变大 (0.1, 0.2 ... 1.0) 然后追加了 0.0
      // 实际上最后追加的 0.0 应该在最前面 if we want sorted

      // 修正逻辑：不使用追加点计算，仅使用生成的点
      // AP = \sum (R_n - R_{n-1}) P_n
      // 但我们的 points 是累计的。

      // 简化实现：直接计算 Precision-Recall 曲线下的面积 (AUC)
      // 这与 average_precision_score 在 sklearn 中略有不同（AP是基于排名的），但数值非常接近
      // 严格实现 AP 需要逐个正样本累加 Precision
    }

    // --- 严格的 AP 实现 ---
    case class Pair(score: Double, label: Double)
    val sorted = y_true.zip(y_score).map(p => Pair(p._2, p._1)).sortBy(-_.score)
    var tp = 0.0
    var sumPrec = 0.0
    val nPos = y_true.count(_ == 1.0)

    for (i <- sorted.indices) {
      if (sorted(i).label == 1.0) {
        tp += 1
        // 当前的 Precision = TP / (i + 1)
        sumPrec += (tp / (i + 1))
      }
    }

    if (nPos == 0) 0.0 else sumPrec / nPos
  }

  // ==========================================
  // 3. 回归指标 (Regression)
  // ==========================================

  /**
   * R2 Score (Coefficient of Determination)
   * R^2 = 1 - (SS_res / SS_tot)
   */
  def r2Score(y_true: Array[Double], y_pred: Array[Double]): Double = {
    require(y_true.length == y_pred.length)
    if (y_true.length < 2) return Double.NaN

    val yMean = y_true.sum / y_true.length
    var ssTot = 0.0
    var ssRes = 0.0

    for (i <- y_true.indices) {
      val diffTot = y_true(i) - yMean
      ssTot += diffTot * diffTot

      val diffRes = y_true(i) - y_pred(i)
      ssRes += diffRes * diffRes
    }

    if (ssTot == 0.0) 0.0 // 如果 y_true 是常数，R2 通常定义为 0 (如果预测正确) 或 负无穷
    else 1.0 - (ssRes / ssTot)
  }
}

// ==========================================
// 测试与演示代码
// ==========================================
@main def demoMetrics(): Unit = {
  import SklearnMetrics.*

  println("--- 1. Classification Metrics ---")
  val y_true = Array(0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
  val y_pred = Array(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)

  println(f"Accuracy:  ${accuracyScore(y_true, y_pred)}%.4f")
  println(f"Precision: ${precisionScore(y_true, y_pred)}%.4f")
  println(f"Recall:    ${recallScore(y_true, y_pred)}%.4f")
  println(f"F1 Score:  ${f1Score(y_true, y_pred)}%.4f")

  val cm = confusionMatrix(y_true, y_pred)
  println("Confusion Matrix:")
  println(s"[[${cm(0)(0)}, ${cm(0)(1)}],\n [${cm(1)(0)}, ${cm(1)(1)}]]")
  // Expected:
  // True: 4 Neg(0), 4 Pos(1)
  // Pred: match..

  println("\n--- 2. ROC & AUC ---")
  // 模拟概率: y_true 对应的前两个是 0, 0 
  // 让我们造一组数据
  val y_true_roc = Array(0.0, 0.0, 1.0, 1.0)
  val y_score_roc = Array(0.1, 0.4, 0.35, 0.8)

  val (fpr, tpr, thres) = rocCurve(y_true_roc, y_score_roc)
  println("ROC Curve:")
  for(i <- fpr.indices) println(f"  Thres=${thres(i)}%.2f -> FPR=${fpr(i)}%.2f, TPR=${tpr(i)}%.2f")

  val aucScore = auc(fpr, tpr)
  println(f"AUC (Trapezoidal): $aucScore%.4f")
  println(f"ROC AUC Score:     ${rocAucScore(y_true_roc, y_score_roc)}%.4f")

  println(f"Average Precision: ${averagePrecisionScore(y_true_roc, y_score_roc)}%.4f")

  println("\n--- 3. Regression Metrics ---")
  val y_reg_true = Array(3.0, -0.5, 2.0, 7.0)
  val y_reg_pred = Array(2.5, 0.0, 2.0, 8.0)
  println(f"R2 Score: ${r2Score(y_reg_true, y_reg_pred)}%.4f") // 应该接近 1
}