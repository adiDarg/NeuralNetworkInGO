package ActivationFunctions

import "gonum.org/v1/gonum/mat"

type ActivationFunction interface {
	Apply(x mat.Vector) mat.Vector
	ApplyDerivative(x mat.Vector) mat.Vector
}
