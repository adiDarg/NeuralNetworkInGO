package LossFunctions

import (
	"math"

	"gonum.org/v1/gonum/mat"
)

type CrossEntropyLoss struct{}

func NewCrossEntropyLoss() *CrossEntropyLoss {
	return &CrossEntropyLoss{}
}
func (CrossEntropyLoss) GetLoss(prediction mat.Vector, expectedResult mat.Vector) float64 {
	var loss float64 = 0.0
	for i := 0; i < expectedResult.Len(); i++ {
		var p float64 = max(prediction.AtVec(i), 1e-15)
		loss += -1 * expectedResult.AtVec(i) * math.Log(p)
	}
	return loss / float64(expectedResult.Len())
}
func (CrossEntropyLoss) GetGradient(prediction mat.Vector, expectedResult mat.Vector) mat.Vector {
	var gradient *mat.VecDense = mat.NewVecDense(expectedResult.Len(), nil)
	for i := 0; i < expectedResult.Len(); i++ {
		probability := prediction.AtVec(i)
		if probability > 1e-15 {
			gradient.SetVec(i, -expectedResult.AtVec(i)/(probability*float64(expectedResult.Len())))
		}
	}
	return gradient
}

func (loss CrossEntropyLoss) GetLossBatch(prediction mat.Matrix, expectedResult mat.Matrix) []float64 {
	rows, cols := validateBatchDimensions(prediction, expectedResult)
	result := make([]float64, rows)
	for row := 0; row < rows; row++ {
		result[row] = loss.GetLoss(batchRow(prediction, row, cols), batchRow(expectedResult, row, cols))
	}
	return result
}
func (loss CrossEntropyLoss) GetGradientBatch(prediction mat.Matrix, expectedResult mat.Matrix) mat.Matrix {
	rows, cols := validateBatchDimensions(prediction, expectedResult)
	result := mat.NewDense(rows, cols, nil)
	for row := range rows {
		gradient := loss.GetGradient(batchRow(prediction, row, cols), batchRow(expectedResult, row, cols))
		for col := range cols {
			result.Set(row, col, gradient.AtVec(col))
		}
	}
	return result
}
