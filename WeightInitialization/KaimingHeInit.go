package WeightInitialization

import (
	"errors"
	"math"
	"math/rand/v2"

	"gonum.org/v1/gonum/mat"
)

type KaimingHeInit struct {
	isFanInMode bool
}

func NewKaimingHeInit(isFanInMode bool) *KaimingHeInit {
	return &KaimingHeInit{isFanInMode: isFanInMode}
}

func (self *KaimingHeInit) InitWeightsAndBiases(weights []*mat.Dense, biases []*mat.VecDense) error {
	for i := range weights {
		if biases[i] == nil || weights[i] == nil {
			return errors.New("must input initialized weights and biases")
		}

		weight := weights[i]
		r, c := weights[i].Dims()

		var n int
		if self.isFanInMode {
			n = r
		} else {
			n = c
		}

		for j := range r {
			for k := range c {
				randVal := rand.NormFloat64() * math.Sqrt(2.0/float64(n))
				weight.Set(j, k, randVal)
			}
		}
	}
	return nil
}
