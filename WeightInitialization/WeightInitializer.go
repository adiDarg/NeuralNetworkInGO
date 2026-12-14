package WeightInitialization

import "gonum.org/v1/gonum/mat"

type WeightInitializer interface {
	InitWeightsAndBiases(weights []*mat.Dense, biases []*mat.VecDense) error
}
