package ActivationFunctions

import "gonum.org/v1/gonum/mat"

type ActivationFunction interface {
	Apply(x mat.Vector) mat.Vector
	ApplyBatch(x mat.Matrix) mat.Matrix
	ApplyDerivative(x mat.Vector) mat.Vector
	ApplyDerivativeBatch(x mat.Matrix) mat.Matrix
}
