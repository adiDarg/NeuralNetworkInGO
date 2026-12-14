package main

import (
	"NeuralNetwork/MNISTDataset"
	"fmt"
)

func main() {
	var dataset *MNISTDataset.MNISTDataset = MNISTDataset.NewMNISTDataset()
	err := dataset.ExtractFromDataset()
	if err != nil {
		fmt.Println(err)
		return
	}
}
