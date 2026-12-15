package NeuralNetwork

import (
	"NeuralNetwork/ActivationFunctions"
	"NeuralNetwork/LossFunctions"
	"NeuralNetwork/WeightInitialization"
	"errors"
	"fmt"
	"math"

	"gonum.org/v1/gonum/mat"
)

type BatchNeuralNetwork struct {
	weights            []*mat.Dense
	biases             []*mat.VecDense
	activationFunction ActivationFunctions.ActivationFunction
	lossFunction       LossFunctions.LossFunction
	rawOutputs         []*mat.Dense
	predictions        []*mat.Dense
	learningRate       float64
}

func NewBatchNeuralNetwork(layerSizes []int, activationFunction ActivationFunctions.ActivationFunction,
	lossFunction LossFunctions.LossFunction, learningRate float64,
	weightInitializer WeightInitialization.WeightInitializer) (*BatchNeuralNetwork, error) {
	if len(layerSizes) < 2 {
		return nil, errors.New("neural network must have at least input and output (2) layers")
	}
	for i, size := range layerSizes {
		if size <= 0 {
			return nil, fmt.Errorf("layer %d must have a positive size, got %d", i, size)
		}
	}
	if activationFunction == nil {
		return nil, errors.New("activation function must not be nil")
	}
	if lossFunction == nil {
		return nil, errors.New("loss function must not be nil")
	}
	if weightInitializer == nil {
		return nil, errors.New("weight initializer must not be nil")
	}
	if learningRate < 0 || math.IsNaN(learningRate) || math.IsInf(learningRate, 0) {
		return nil, fmt.Errorf("learning rate must be finite and non-negative, got %v", learningRate)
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
	var network *BatchNeuralNetwork = &BatchNeuralNetwork{
		weights: weights, biases: biases,
		activationFunction: activationFunction,
		lossFunction:       lossFunction,
		rawOutputs:         make([]*mat.Dense, 0),
		predictions:        make([]*mat.Dense, 0),
		learningRate:       learningRate,
	}
	return network, nil
}

func (self *BatchNeuralNetwork) BatchPredict(input mat.Matrix, isForLearning bool) mat.Matrix {
	batchSize, inputSize := input.Dims()
	// Input is treated as prediction of 0th layer in backpropagation
	if isForLearning {
		self.clearPredictionMemory()
		var inputCopy *mat.Dense = mat.NewDense(batchSize, inputSize, nil)
		inputCopy.Copy(input)
		self.predictions = append(self.predictions, inputCopy)
	}

	var prevAct *mat.Dense = mat.NewDense(batchSize, inputSize, nil)
	prevAct.Copy(input)

	var result *mat.Dense
	for i, weight := range self.weights {
		var _, outDim int = weight.Dims()
		var rawOut *mat.Dense = mat.NewDense(batchSize, outDim, nil)
		// batchSize x inputSize, inDim x outDim
		rawOut.Mul(prevAct, weight)
		// Add each neuron's bias to every sample.
		for sample := range batchSize {
			for neuron := range outDim {
				rawOut.Set(sample, neuron, rawOut.At(sample, neuron)+self.biases[i].AtVec(neuron))
			}
		}

		if isForLearning {
			var rawOutCopy *mat.Dense = mat.NewDense(batchSize, outDim, nil)
			rawOutCopy.Copy(rawOut)
			self.rawOutputs = append(self.rawOutputs, rawOutCopy)
		}

		var ok bool
		// batchSize x outDim
		result, ok = self.activationFunction.ApplyBatch(rawOut).(*mat.Dense)
		if !ok {
			panic("Result of activation function cannot be cast to *mat.Dense")
		}

		if isForLearning {
			var predVal *mat.Dense = mat.NewDense(batchSize, outDim, nil)
			predVal.Copy(result)
			self.predictions = append(self.predictions, predVal)
		}

		prevAct = mat.NewDense(batchSize, outDim, nil)
		prevAct.Copy(result)
	}
	return result
}

func (self *BatchNeuralNetwork) LearnBatch(expectedResults mat.Matrix) error {
	defer self.clearPredictionMemory()

	if expectedResults == nil {
		return errors.New("expected results must not be nil")
	}
	batchSize, outputSize := expectedResults.Dims()
	if batchSize == 0 || outputSize == 0 {
		return fmt.Errorf("expected results must have positive dimensions, got %d x %d", batchSize, outputSize)
	}
	layerCount := len(self.weights)
	if layerCount == 0 || self.activationFunction == nil || self.lossFunction == nil {
		return errors.New("batch neural network is not fully initialized")
	}
	if len(self.biases) != layerCount {
		return fmt.Errorf("network has %d weight layers but %d bias layers", layerCount, len(self.biases))
	}
	if len(self.rawOutputs) != layerCount || len(self.predictions) != layerCount+1 {
		return fmt.Errorf("recorded history mismatch: got %d raw outputs and %d predictions for %d layers; call BatchPredict once with isForLearning=true", len(self.rawOutputs), len(self.predictions), layerCount)
	}
	if self.predictions[layerCount] == nil {
		return errors.New("recorded output prediction is nil")
	}
	if rows, cols := self.predictions[layerCount].Dims(); rows != batchSize || cols != outputSize {
		return fmt.Errorf("prediction dimensions are %d x %d, expected %d x %d", rows, cols, batchSize, outputSize)
	}

	for i, weight := range self.weights {
		if weight == nil || self.biases[i] == nil || self.rawOutputs[i] == nil || self.predictions[i] == nil {
			return fmt.Errorf("layer %d has incomplete weights, biases, or recorded history", i)
		}
		inputSize, layerOutputSize := weight.Dims()
		predictionRows, predictionCols := self.predictions[i].Dims()
		rawRows, rawCols := self.rawOutputs[i].Dims()
		if predictionRows != batchSize || predictionCols != inputSize {
			return fmt.Errorf("layer %d input activation dimensions are %d x %d, expected %d x %d", i, predictionRows, predictionCols, batchSize, inputSize)
		}
		if rawRows != batchSize || rawCols != layerOutputSize {
			return fmt.Errorf("layer %d raw output dimensions are %d x %d, expected %d x %d", i, rawRows, rawCols, batchSize, layerOutputSize)
		}

	}

	gradient := self.lossFunction.GetGradientBatch(self.predictions[layerCount], expectedResults)
	if rows, cols := gradient.Dims(); rows != batchSize || cols != outputSize {
		return fmt.Errorf("loss gradient dimensions are %d x %d, expected %d x %d", rows, cols, batchSize, outputSize)
	}

	weightChanges := make([]*mat.Dense, layerCount)
	biasChanges := make([]*mat.VecDense, layerCount)
	for i := layerCount - 1; i >= 0; i-- {
		weight := self.weights[i]
		inputSize, layerOutputSize := weight.Dims()
		derivative := self.activationFunction.ApplyDerivativeBatch(self.rawOutputs[i])
		if rows, cols := derivative.Dims(); rows != batchSize || cols != layerOutputSize {
			return fmt.Errorf("activation derivative for layer %d has dimensions %d x %d, expected %d x %d", i, rows, cols, batchSize, layerOutputSize)
		}

		delta := mat.NewDense(batchSize, layerOutputSize, nil)
		delta.MulElem(gradient, derivative)

		weightChange := mat.NewDense(inputSize, layerOutputSize, nil)
		weightChange.Mul(self.predictions[i].T(), delta)
		weightChange.Scale(self.learningRate/float64(batchSize), weightChange)
		weightChanges[i] = weightChange

		biasChange := mat.NewVecDense(layerOutputSize, nil)
		for neuron := range layerOutputSize {
			var sum float64
			for sample := range batchSize {
				sum += delta.At(sample, neuron)
			}
			biasChange.SetVec(neuron, self.learningRate*sum/float64(batchSize))
		}
		biasChanges[i] = biasChange

		if i > 0 {
			prevGradient := mat.NewDense(batchSize, inputSize, nil)
			prevGradient.Mul(delta, weight.T())
			gradient = prevGradient
		}
	}

	for i := range self.weights {
		self.weights[i].Sub(self.weights[i], weightChanges[i])
		self.biases[i].SubVec(self.biases[i], biasChanges[i])
	}
	return nil
}

func (self *BatchNeuralNetwork) clearPredictionMemory() {
	self.rawOutputs = self.rawOutputs[:0]
	self.predictions = self.predictions[:0]
}
