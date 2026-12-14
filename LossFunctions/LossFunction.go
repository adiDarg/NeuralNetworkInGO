package LossFunctions

import "gonum.org/v1/gonum/mat"

type LossFunction interface {
	GetLoss(prediction mat.Vector, expectedResult mat.Vector) float64
	GetGradient(prediction mat.Vector, expectedResult mat.Vector) mat.Vector
}
