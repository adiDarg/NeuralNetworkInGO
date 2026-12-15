package NeuralNetwork

import (
	"NeuralNetwork/ActivationFunctions"
	"NeuralNetwork/LossFunctions"
	"NeuralNetwork/WeightInitialization"
	"errors"
	"fmt"

	"gonum.org/v1/gonum/mat"
)

type NeuralNetwork struct {
	weights            []*mat.Dense
	biases             []*mat.VecDense
	activationFunction ActivationFunctions.ActivationFunction
	lossFunction       LossFunctions.LossFunction
	rawOutputs         [][]*mat.VecDense
	predictions        [][]*mat.VecDense
	learningRate       float64
}

func NewNeuralNetwork(layerSizes []int, activationFunction ActivationFunctions.ActivationFunction,
	lossFunction LossFunctions.LossFunction, learningRate float64,
	weightInitializer WeightInitialization.WeightInitializer) (*NeuralNetwork, error) {
	if len(layerSizes) < 2 {
		return nil, errors.New("neural network must have at least input and output (2) layers")
	}
	var weights []*mat.Dense
	var biases []*mat.VecDense
	for i := 1; i < len(layerSizes); i++ {
		weights = append(weights, mat.NewDense(layerSizes[i-1], layerSizes[i], nil))
		biases = append(biases, mat.NewVecDense(layerSizes[i], nil))
	}
	err := weightInitializer.InitWeightsAndBiases(weights, biases)
	if err != nil {
		return nil, err
	}
	var network *NeuralNetwork = &NeuralNetwork{
		weights: weights, biases: biases,
		activationFunction: activationFunction,
		lossFunction:       lossFunction,
		rawOutputs:         make([][]*mat.VecDense, 0),
		predictions:        make([][]*mat.VecDense, 0),
		learningRate:       learningRate,
	}
	return network, nil
}

func (self *NeuralNetwork) Predict(input mat.Vector, isForLearning bool) mat.Vector {
	var batchIndex int

	// Input is treated as prediction of 0th layer in backpropagation
	if isForLearning {
		self.rawOutputs = append(self.rawOutputs, make([]*mat.VecDense, 0))
		self.predictions = append(self.predictions, make([]*mat.VecDense, 0))
		batchIndex = len(self.rawOutputs) - 1

		var inputCopy *mat.VecDense = mat.NewVecDense(input.Len(), nil)
		inputCopy.CopyVec(input)
		self.predictions[batchIndex] = append(self.predictions[batchIndex], inputCopy)
	}

	var prevAct *mat.VecDense = mat.NewVecDense(input.Len(), nil)
	prevAct.CopyVec(input)

	var result *mat.VecDense
	for i, weight := range self.weights {
		var _, outDim int = weight.Dims()
		var rawVec *mat.VecDense = mat.NewVecDense(outDim, nil)
		rawVec.MulVec(weight.T(), prevAct)
		rawVec.AddVec(rawVec, self.biases[i])

		if isForLearning {
			var rawVal *mat.VecDense = mat.NewVecDense(rawVec.Len(), nil)
			rawVal.CopyVec(rawVec)
			self.rawOutputs[batchIndex] = append(self.rawOutputs[batchIndex], rawVal)
		}

		var ok bool
		result, ok = self.activationFunction.Apply(rawVec).(*mat.VecDense)
		if !ok {
			panic("Result of activation function cannot be cast to *mat.VecDense")
		}

		if isForLearning {
			var predVal *mat.VecDense = mat.NewVecDense(result.Len(), nil)
			predVal.CopyVec(result)
			self.predictions[batchIndex] = append(self.predictions[batchIndex], predVal)
		}

		prevAct = mat.NewVecDense(result.Len(), nil)
		prevAct.CopyVec(result)
	}
	return result
}

func (self *NeuralNetwork) LearnBatch(predictions []mat.Vector, expectedResults []mat.Vector, batchSize int) error {
	defer self.clearPredictionMemory()
	if len(self.rawOutputs) < batchSize || len(self.predictions) < batchSize {
		return fmt.Errorf(
			"recorded history mismatch: got %d rawOutputs and %d predictions for batch size %d",
			len(self.rawOutputs),
			len(self.predictions),
			batchSize,
		)
	}
	var gradients []mat.Vector = make([]mat.Vector, 0)
	for i := range predictions {
		gradients = append(gradients, self.lossFunction.GetGradient(predictions[i], expectedResults[i]))
	}

	var finalWeightsMods []*mat.Dense = make([]*mat.Dense, len(self.weights))
	var finalBiasMods []*mat.VecDense = make([]*mat.VecDense, len(self.biases))

	for i := range predictions {
		var currGradient *mat.VecDense = mat.NewVecDense(gradients[i].Len(), nil)
		currGradient.CopyVec(gradients[i])
		for j := len(self.weights) - 1; j >= 0; j-- {
			// Calculate gradient for previous layer
			r, c := self.weights[j].Dims()
			var delta *mat.VecDense = mat.NewVecDense(c, nil)
			delta.MulElemVec(currGradient, self.activationFunction.ApplyDerivative(self.rawOutputs[i][j]))

			// Calculate mod to weights from batch sample (i)
			var weightsMod *mat.Dense = mat.NewDense(r, c, nil)
			// Taking predictions[i][j] instead of [i][j-1] because the data structured is compiled with input as first element
			// instead of adding an 'input' variable and checking if we are at first layer
			weightsMod.Mul(self.predictions[i][j], delta.T())
			if finalWeightsMods[j] == nil {
				finalWeightsMods[j] = mat.NewDense(r, c, nil)
			}
			finalWeightsMods[j].Add(finalWeightsMods[j], weightsMod)
			// Calculate mod to biases from batch sample (i)
			if finalBiasMods[j] == nil {
				finalBiasMods[j] = mat.NewVecDense(c, nil)
			}
			finalBiasMods[j].AddVec(finalBiasMods[j], delta)
			// For next iteration
			prevGrad := mat.NewVecDense(r, nil)
			prevGrad.MulVec(self.weights[j], delta)
			currGradient = prevGrad
		}

	}
	for i := 0; i < len(self.weights); i++ {
		finalWeightsMods[i].Scale(self.learningRate/float64(batchSize), finalWeightsMods[i])
		self.weights[i].Sub(self.weights[i], finalWeightsMods[i])

		finalBiasMods[i].ScaleVec(self.learningRate/float64(batchSize), finalBiasMods[i])
		self.biases[i].SubVec(self.biases[i], finalBiasMods[i])
	}
	return nil
}

func (self *NeuralNetwork) clearPredictionMemory() {
	self.rawOutputs = self.rawOutputs[:0]
	self.predictions = self.predictions[:0]
}
