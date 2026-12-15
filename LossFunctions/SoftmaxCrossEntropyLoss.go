package LossFunctions

import (
	"math"

	"gonum.org/v1/gonum/mat"
)

type SoftmaxCrossEntropyLoss struct {
	crossEntropyLoss *CrossEntropyLoss
}

func NewSoftmaxCrossEntropyLoss() *SoftmaxCrossEntropyLoss {
	return &SoftmaxCrossEntropyLoss{crossEntropyLoss: NewCrossEntropyLoss()}
}

func (self *SoftmaxCrossEntropyLoss) GetLoss(prediction mat.Vector, expectedResult mat.Vector) float64 {
	var softMaxPred mat.Vector = GetSoftMax(prediction)
	return self.crossEntropyLoss.GetLoss(softMaxPred, expectedResult)
}
func (self *SoftmaxCrossEntropyLoss) GetGradient(prediction mat.Vector, expectedResult mat.Vector) mat.Vector {
	var softMaxPred mat.Vector = GetSoftMax(prediction)
	var gradient *mat.VecDense = mat.NewVecDense(softMaxPred.Len(), nil)
	gradient.SubVec(softMaxPred, expectedResult)
	gradient.ScaleVec(1/float64(expectedResult.Len()), gradient)
	return gradient
}
func GetSoftMax(x mat.Vector) mat.Vector {
	var n int = x.Len()
	var result *mat.VecDense = mat.NewVecDense(n, nil)
	if n == 0 {
		return result
	}

	var maxVal float64 = mat.Max(x)
	expSum := 0.0
	for i := 0; i < n; i++ {
		expVal := math.Exp(x.AtVec(i) - maxVal)
		result.SetVec(i, expVal)
		expSum += expVal
	}

	result.ScaleVec(1.0/expSum, result)
	return result
}

func (self *SoftmaxCrossEntropyLoss) GetLossBatch(prediction mat.Matrix, expectedResult mat.Matrix) []float64 {
	rows, cols := validateBatchDimensions(prediction, expectedResult)
	result := make([]float64, rows)
	for row := range rows {
		result[row] = self.GetLoss(batchRow(prediction, row, cols), batchRow(expectedResult, row, cols))
	}
	return result
}

func (self *SoftmaxCrossEntropyLoss) GetGradientBatch(prediction mat.Matrix, expectedResult mat.Matrix) mat.Matrix {
	rows, cols := validateBatchDimensions(prediction, expectedResult)
	result := mat.NewDense(rows, cols, nil)
	for row := range rows {
		gradient := self.GetGradient(batchRow(prediction, row, cols), batchRow(expectedResult, row, cols))
		for col := range cols {
			result.Set(row, col, gradient.AtVec(col))
		}
	}
	return result
}
