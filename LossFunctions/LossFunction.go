package LossFunctions

import "gonum.org/v1/gonum/mat"

type LossFunction interface {
	GetLoss(prediction mat.Vector, expectedResult mat.Vector) float64
	GetGradient(prediction mat.Vector, expectedResult mat.Vector) mat.Vector
	GetLossBatch(prediction mat.Matrix, expectedResult mat.Matrix) []float64
	GetGradientBatch(prediction mat.Matrix, expectedResult mat.Matrix) mat.Matrix
}

func validateBatchDimensions(prediction, expectedResult mat.Matrix) (int, int) {
	rows, cols := prediction.Dims()
	expectedRows, expectedCols := expectedResult.Dims()
	if rows != expectedRows || cols != expectedCols {
		panic("prediction and expected-result batch dimensions must match")
	}
	return rows, cols
}

func batchRow(matrix mat.Matrix, row int, cols int) *mat.VecDense {
	values := make([]float64, cols)
	for col := 0; col < cols; col++ {
		values[col] = matrix.At(row, col)
	}
	return mat.NewVecDense(cols, values)
}
