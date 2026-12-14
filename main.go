package main

import (
	"NeuralNetwork/ActivationFunctions"
	"NeuralNetwork/LossFunctions"
	"NeuralNetwork/NeuralNetwork"
	"fmt"

	"gonum.org/v1/gonum/mat"
)

func main() {
	var activation *ActivationFunctions.ReLU = ActivationFunctions.NewReLU()
	var loss *LossFunctions.SoftmaxCrossEntropyLoss = LossFunctions.NewSoftmaxCrossEntropyLoss()
	layers := []int{2, 2}
	learningRate := 0.05
	var network, err = NeuralNetwork.NewNeuralNetwork(layers, activation, loss, learningRate)
	if err != nil {
		fmt.Printf("Failed to create network: %s\n", err.Error())
	}
	if network == nil {
		return
	}
	var input *mat.VecDense = mat.NewVecDense(2, []float64{1.2, 2.4})
	var outputs []mat.Vector = make([]mat.Vector, 0)
	output := network.Predict(input)
	outputs = append(outputs, output)
	err = network.LearnBatch(outputs, outputs)
	output = network.Predict(input)
	err = network.LearnBatch(outputs, outputs)
	output = network.Predict(input)
	err = network.LearnBatch(outputs, outputs)
	output = network.Predict(input)
	err = network.LearnBatch(outputs, outputs)
	if err != nil {
		fmt.Println(err.Error())
		return
	}
	output = network.Predict(input)
	fmt.Println(output)
}
