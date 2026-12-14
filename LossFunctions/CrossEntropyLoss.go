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
	gradient.SubVec(prediction, expectedResult)
	return gradient
}
