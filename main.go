package main

import (
	"NeuralNetwork/ActivationFunctions"
	"NeuralNetwork/LossFunctions"
	"NeuralNetwork/MNISTDataset"
	"NeuralNetwork/NeuralNetwork"
	"NeuralNetwork/WeightInitialization"
	"fmt"
	"image/color"
	"math/rand/v2"
	"time"

	"fyne.io/fyne/v2"
	"gonum.org/v1/gonum/mat"

	"fyne.io/fyne/v2/app"
	"fyne.io/fyne/v2/canvas"
	"fyne.io/fyne/v2/container"
)

var (
	whiteColor = color.NRGBA{R: 255, G: 255, B: 255, A: 255}
	blackColor = color.NRGBA{R: 20, G: 20, B: 20, A: 255}
	gridColor  = color.NRGBA{R: 220, G: 220, B: 220, A: 255}
	blueColor  = color.NRGBA{R: 30, G: 110, B: 220, A: 255}
)

type appConfig struct {
	batchSize          int
	epochs             int
	learningRate       float64
	hiddenLayerSizes   []int
	activationFunction ActivationFunctions.ActivationFunction
	lossFunction       LossFunctions.LossFunction
	weightInitializer  WeightInitialization.WeightInitializer
}

func main() {
	cfg := appConfig{
		batchSize:          64,
		epochs:             10,
		learningRate:       0.2,
		hiddenLayerSizes:   []int{392, 196, 128, 64},
		activationFunction: ActivationFunctions.NewReLU(),
		lossFunction:       LossFunctions.NewSoftmaxCrossEntropyLoss(),
		weightInitializer:  WeightInitialization.NewKaimingHeInit(true),
	}

	dataset, err := loadMNIST()
	if err != nil {
		fmt.Println(err)
		return
	}

	net, err := buildNetwork(dataset, cfg)
	if err != nil {
		fmt.Println(err)
		return
	}

	accuracies, err := trainAndEvaluateEpochs(net, dataset, cfg)
	if err != nil {
		fmt.Println(err)
		return
	}

	testStart := time.Now()
	finalAcc, err := evaluateAccuracy(net, dataset.TestImages, dataset.TestLabels)
	if err != nil {
		fmt.Println(err)
		return
	}
	testElapsed := time.Since(testStart)

	fmt.Printf("Final test accuracy: %.4f (evaluated in %s)\n\n", finalAcc, testElapsed)
	renderAccuracyGraph(accuracies)
}

func loadMNIST() (*MNISTDataset.MNISTDataset, error) {
	dataset := MNISTDataset.NewMNISTDataset()
	if err := dataset.ExtractFromDataset(); err != nil {
		return nil, err
	}
	return dataset, nil
}

func buildNetwork(dataset *MNISTDataset.MNISTDataset, cfg appConfig) (*NeuralNetwork.BatchNeuralNetwork, error) {
	if dataset == nil || len(dataset.TrainImages) == 0 || len(dataset.TrainLabels) == 0 {
		return nil, fmt.Errorf("training dataset must contain images and labels")
	}
	if len(dataset.TrainImages) != len(dataset.TrainLabels) {
		return nil, fmt.Errorf("training image count %d does not match label count %d", len(dataset.TrainImages), len(dataset.TrainLabels))
	}
	if dataset.TrainImages[0] == nil || dataset.TrainLabels[0] == nil {
		return nil, fmt.Errorf("training image and label vectors must not be nil")
	}
	inputSize := dataset.TrainImages[0].Len()
	outputSize := dataset.TrainLabels[0].Len()
	layerSizes := make([]int, 0, len(cfg.hiddenLayerSizes)+2)
	layerSizes = append(layerSizes, inputSize)
	layerSizes = append(layerSizes, cfg.hiddenLayerSizes...)
	layerSizes = append(layerSizes, outputSize)

	return NeuralNetwork.NewBatchNeuralNetwork(
		layerSizes,
		cfg.activationFunction,
		cfg.lossFunction,
		cfg.learningRate,
		cfg.weightInitializer,
	)
}

func trainAndEvaluateEpochs(
	net *NeuralNetwork.BatchNeuralNetwork,
	dataset *MNISTDataset.MNISTDataset,
	cfg appConfig,
) ([]float64, error) {
	if dataset == nil {
		return nil, fmt.Errorf("dataset must not be nil")
	}
	if cfg.epochs < 0 {
		return nil, fmt.Errorf("epoch count must not be negative, got %d", cfg.epochs)
	}
	if cfg.batchSize <= 0 {
		return nil, fmt.Errorf("batch size must be positive, got %d", cfg.batchSize)
	}
	accuracies := make([]float64, 0, cfg.epochs)

	for epoch := range cfg.epochs {
		fmt.Printf("Starting epoch %d...\n", epoch)
		start := time.Now()
		if err := runEpoch(net, dataset.TrainImages, dataset.TrainLabels, cfg.batchSize); err != nil {
			return nil, fmt.Errorf("epoch %d: %w", epoch, err)
		}

		acc, err := evaluateAccuracy(net, dataset.TestImages, dataset.TestLabels)
		if err != nil {
			return nil, fmt.Errorf("epoch %d evaluation: %w", epoch, err)
		}
		accuracies = append(accuracies, acc)

		elapsed := time.Since(start)

		fmt.Printf("Epoch %d | time: %s | test accuracy: %.4f\n", epoch, elapsed, acc)

		shuffleDataset(dataset.TrainImages, dataset.TrainLabels)
	}

	return accuracies, nil
}

func runEpoch(
	net *NeuralNetwork.BatchNeuralNetwork,
	images []mat.MutableVector,
	labels []mat.MutableVector,
	batchSize int,
) error {
	if batchSize <= 0 {
		return fmt.Errorf("batch size must be positive, got %d", batchSize)
	}
	if len(images) != len(labels) {
		return fmt.Errorf("image count %d does not match label count %d", len(images), len(labels))
	}
	if net == nil {
		return fmt.Errorf("network must not be nil")
	}
	if len(images) == 0 {
		return nil
	}
	if images[0] == nil || labels[0] == nil {
		return fmt.Errorf("image and label vectors must not be nil")
	}

	inputSize := images[0].Len()
	outputSize := labels[0].Len()
	if inputSize == 0 || outputSize == 0 {
		return fmt.Errorf("image and label vectors must have positive lengths")
	}
	for i := range images {
		if images[i] == nil || images[i].Len() != inputSize {
			return fmt.Errorf("image %d has an invalid or inconsistent length", i)
		}
		if labels[i] == nil || labels[i].Len() != outputSize {
			return fmt.Errorf("label %d has an invalid or inconsistent length", i)
		}
	}

	for i := 0; i < len(images); i += batchSize {
		currentBatchSize := min(batchSize, len(images)-i)
		imageBatch := mat.NewDense(currentBatchSize, inputSize, nil)
		expectedBatch := mat.NewDense(currentBatchSize, outputSize, nil)
		for j := 0; j < currentBatchSize; j++ {
			for k := 0; k < inputSize; k++ {
				imageBatch.Set(j, k, images[i+j].AtVec(k))
			}
			for k := 0; k < outputSize; k++ {
				expectedBatch.Set(j, k, labels[i+j].AtVec(k))
			}
		}
		net.BatchPredict(imageBatch, true)

		if err := net.LearnBatch(expectedBatch); err != nil {
			return err
		}
	}

	return nil
}

func evaluateAccuracy(net *NeuralNetwork.BatchNeuralNetwork, images []mat.MutableVector, labels []mat.MutableVector) (float64, error) {
	if len(images) != len(labels) {
		return 0, fmt.Errorf("image count %d does not match label count %d", len(images), len(labels))
	}
	if len(images) == 0 {
		return 0, nil
	}
	if net == nil {
		return 0, fmt.Errorf("network must not be nil")
	}
	if images[0] == nil || labels[0] == nil {
		return 0, fmt.Errorf("image and label vectors must not be nil")
	}
	inputSize := images[0].Len()
	outputSize := labels[0].Len()
	if inputSize == 0 || outputSize == 0 {
		return 0, fmt.Errorf("image and label vectors must have positive lengths")
	}
	for i := range images {
		if images[i] == nil || images[i].Len() != inputSize {
			return 0, fmt.Errorf("image %d has an invalid or inconsistent length", i)
		}
		if labels[i] == nil || labels[i].Len() != outputSize {
			return 0, fmt.Errorf("label %d has an invalid or inconsistent length", i)
		}
	}
	correct := 0
	for i := range images {
		image := mat.NewDense(1, inputSize, nil)
		for feature := 0; feature < inputSize; feature++ {
			image.Set(0, feature, images[i].AtVec(feature))
		}
		pred := net.BatchPredict(image, false)
		if isCorrectPrediction(pred, labels[i]) {
			correct++
		}
	}
	return float64(correct) / float64(len(images)), nil
}

func shuffleDataset(images []mat.MutableVector, labels []mat.MutableVector) {
	rand.Shuffle(len(images), func(i, j int) {
		images[i], images[j] = images[j], images[i]
		labels[i], labels[j] = labels[j], labels[i]
	})
}

func renderAccuracyGraph(accuracies []float64) {
	a := app.New()
	w := a.NewWindow("Accuracy Over Epochs")

	const (
		width  = float32(640)
		height = float32(420)
		padL   = float32(30)
		padR   = float32(30)
		padT   = float32(30)
		padB   = float32(30)
	)

	plotW := width - padL - padR
	plotH := height - padT - padB

	objects := []fyne.CanvasObject{
		canvas.NewRectangle(whiteColor),
	}

	// Axes
	xAxis := canvas.NewLine(blackColor)
	xAxis.Position1 = fyne.NewPos(padL, padT+plotH)
	xAxis.Position2 = fyne.NewPos(padL+plotW, padT+plotH)
	xAxis.StrokeWidth = 2

	yAxis := canvas.NewLine(blackColor)
	yAxis.Position1 = fyne.NewPos(padL, padT)
	yAxis.Position2 = fyne.NewPos(padL, padT+plotH)
	yAxis.StrokeWidth = 2

	objects = append(objects, xAxis, yAxis)

	// Y-axis ticks (0% to 100%)
	for i := 0; i <= 5; i++ {
		frac := float32(i) / 5.0
		y := padT + plotH - frac*plotH

		grid := canvas.NewLine(gridColor)
		grid.Position1 = fyne.NewPos(padL, y)
		grid.Position2 = fyne.NewPos(padL+plotW, y)
		grid.StrokeWidth = 1

		label := canvas.NewText(fmt.Sprintf("%d%%", i*20), blackColor)
		label.TextSize = 11
		label.Move(fyne.NewPos(12, y-8))

		objects = append(objects, grid, label)
	}

	if len(accuracies) == 0 {
		w.SetContent(container.NewWithoutLayout(objects...))
		w.Resize(fyne.NewSize(width, height))
		w.ShowAndRun()
		return
	}

	// Plot points and connecting lines
	points := make([]fyne.Position, len(accuracies))
	for i, acc := range accuracies {
		if acc < 0 {
			acc = 0
		} else if acc > 1 {
			acc = 1
		}

		var xFrac float32
		if len(accuracies) > 1 {
			xFrac = float32(i) / float32(len(accuracies)-1)
		}

		x := padL + xFrac*plotW
		y := padT + plotH - float32(acc)*plotH
		points[i] = fyne.NewPos(x, y)

		dot := canvas.NewCircle(blueColor)
		dot.Resize(fyne.NewSize(8, 8))
		dot.Move(fyne.NewPos(x-4, y-4))

		xLabel := canvas.NewText(fmt.Sprintf("%d", i), blackColor)
		xLabel.TextSize = 11
		xLabel.Move(fyne.NewPos(x-4, padT+plotH+8))

		objects = append(objects, dot, xLabel)
	}

	for i := 0; i < len(points)-1; i++ {
		seg := canvas.NewLine(blueColor)
		seg.Position1 = points[i]
		seg.Position2 = points[i+1]
		seg.StrokeWidth = 2.5
		objects = append(objects, seg)
	}

	xTitle := canvas.NewText("Epoch", blackColor)
	xTitle.TextSize = 13
	xTitle.TextStyle = fyne.TextStyle{Bold: true}
	xTitle.Move(fyne.NewPos(padL+plotW/2-18, height-22))
	objects = append(objects, xTitle)

	w.SetContent(container.NewWithoutLayout(objects...))
	w.Resize(fyne.NewSize(width, height))
	w.ShowAndRun()
}
func isCorrectPrediction(prediction mat.Matrix, expectedResult mat.Vector) bool {
	if prediction == nil || expectedResult == nil {
		return false
	}
	rows, n := prediction.Dims()
	if rows != 1 || n == 0 || n != expectedResult.Len() {
		return false
	}
	maxIdx := 0
	maxVal := prediction.At(0, 0)

	for i := 1; i < n; i++ {
		if v := prediction.At(0, i); v > maxVal {
			maxVal = v
			maxIdx = i
		}
	}

	// Simply check if expectedResult has 1 at prediction's max index
	return expectedResult.AtVec(maxIdx) == 1
}
