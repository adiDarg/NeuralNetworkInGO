package main

import (
	"NeuralNetwork/ActivationFunctions"
	"NeuralNetwork/LossFunctions"
	"NeuralNetwork/NeuralNetwork"
	"NeuralNetwork/WeightInitialization"
	"fmt"
	"math/rand/v2"

	"gonum.org/v1/gonum/mat"
)

func main() {
	testBasicExample()
}

func testBasicExample() {
	var activation *ActivationFunctions.ReLU = ActivationFunctions.NewReLU()
	var loss *LossFunctions.SoftmaxCrossEntropyLoss = LossFunctions.NewSoftmaxCrossEntropyLoss()
	inputSize := 10
	layers := []int{inputSize, 10, inputSize}
	learningRate := 0.05
	initializer := WeightInitialization.NewKaimingHeInit(false)
	var network, err = NeuralNetwork.NewNeuralNetwork(layers, activation, loss, learningRate, initializer)
	if err != nil {
		fmt.Printf("Failed to create network: %s\n", err.Error())
	}
	if network == nil {
		return
	}
	numBatches := 7500
	batchSize := 100
	for range numBatches {
		var predictions []mat.Vector = make([]mat.Vector, batchSize)
		var expectedResults []mat.Vector = make([]mat.Vector, batchSize)
		for j := range batchSize {
			var input mat.MutableVector = mat.NewVecDense(inputSize, nil)
			var maxK int = 0
			for k := range inputSize {
				input.SetVec(k, rand.Float64())
				if input.AtVec(k) > input.AtVec(maxK) {
					maxK = k
				}
			}
			var output mat.MutableVector = mat.NewVecDense(inputSize, nil)
			for k := range inputSize {
				if k == maxK {
					output.SetVec(k, 1)
				} else {
					output.SetVec(k, 0)
				}
			}

			predictions[j] = network.Predict(input, true)
			expectedResults[j] = output
		}
		err := network.LearnBatch(predictions, expectedResults)
		if err != nil {
			fmt.Print(err.Error())
			return
		}
	}
	var numTests int = 1000
	var numCorrect int = 0
	for range numTests {
		var input mat.MutableVector = mat.NewVecDense(inputSize, nil)
		var maxK int = 0
		for k := range inputSize {
			input.SetVec(k, rand.Float64())
			if input.AtVec(k) > input.AtVec(maxK) {
				maxK = k
			}
		}
		prediction := network.Predict(input, false)
		if maxArg(prediction) == maxK {
			numCorrect++
		}
	}
	fmt.Printf("Correct answers: %v / %v", numCorrect, numTests)
}

func maxArg(vector mat.Vector) int {
	if vector.Len() == 0 {
		return -1
	}
	index := 0
	for i := range vector.Len() {
		if vector.AtVec(i) > vector.AtVec(index) {
			index = i
		}
	}
	return index
}
