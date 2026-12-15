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

type trainConfig struct {
	batchSize    int
	epochs       int
	learningRate float64
}

func main() {
	dataset, err := loadMNIST()
	if err != nil {
		fmt.Println(err)
		return
	}

	net, err := buildNetwork(dataset)
	if err != nil {
		fmt.Println(err)
		return
	}

	cfg := trainConfig{
		batchSize: 64,
		epochs:    10,
	}

	accuracies, err := trainAndEvaluateEpochs(net, dataset, cfg)
	if err != nil {
		fmt.Println(err)
		return
	}

	testStart := time.Now()
	finalAcc := evaluateAccuracy(net, dataset.TestImages, dataset.TestLabels)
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

func buildNetwork(dataset *MNISTDataset.MNISTDataset) (*NeuralNetwork.NeuralNetwork, error) {
	inputSize := dataset.TrainImages[0].Len()
	outputSize := dataset.TrainLabels[0].Len()

	layerSizes := []int{inputSize, 392, 196, outputSize}
	activation := ActivationFunctions.NewReLU()
	loss := LossFunctions.NewSoftmaxCrossEntropyLoss()
	weightInit := WeightInitialization.NewKaimingHeInit(true)

	return NeuralNetwork.NewNeuralNetwork(layerSizes, activation, loss, 0.05, weightInit)
}

func trainAndEvaluateEpochs(
	net *NeuralNetwork.NeuralNetwork,
	dataset *MNISTDataset.MNISTDataset,
	cfg trainConfig,
) ([]float64, error) {
	accuracies := make([]float64, 0, cfg.epochs)

	for epoch := range cfg.epochs {
		fmt.Printf("Starting epoch %d...\n", epoch)
		start := time.Now()
		if err := runEpoch(net, dataset.TrainImages, dataset.TrainLabels, cfg.batchSize); err != nil {
			return nil, fmt.Errorf("epoch %d: %w", epoch, err)
		}

		acc := evaluateAccuracy(net, dataset.TestImages, dataset.TestLabels)
		accuracies = append(accuracies, acc)

		elapsed := time.Since(start)

		fmt.Printf("Epoch %d | time: %s | test accuracy: %.4f\n", epoch, elapsed, acc)

		shuffleDataset(dataset.TrainImages, dataset.TrainLabels)
	}

	return accuracies, nil
}

func runEpoch(
	net *NeuralNetwork.NeuralNetwork,
	images []mat.MutableVector,
	labels []mat.MutableVector,
	batchSize int,
) error {
	predictions := make([]mat.Vector, 0, batchSize)
	expected := make([]mat.Vector, 0, batchSize)

	for i := range images {
		predictions = append(predictions, net.Predict(images[i], true))
		expected = append(expected, labels[i])

		if len(predictions) == batchSize {
			if err := net.LearnBatch(predictions, expected, batchSize); err != nil {
				return err
			}
			predictions = predictions[:0]
			expected = expected[:0]
		}
	}

	if len(predictions) > 0 {
		if err := net.LearnBatch(predictions, expected, len(predictions)); err != nil {
			return err
		}
	}

	return nil
}

func evaluateAccuracy(net *NeuralNetwork.NeuralNetwork, images []mat.MutableVector, labels []mat.MutableVector) float64 {
	if len(images) == 0 {
		return 0
	}
	correct := 0
	for i := range images {
		pred := net.Predict(images[i], false)
		if isCorrectPrediction(pred, labels[i]) {
			correct++
		}
	}
	return float64(correct) / float64(len(images))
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
func isCorrectPrediction(prediction, expectedResult mat.Vector) bool {
	n := prediction.Len()
	maxIdx := 0
	maxVal := prediction.AtVec(0)

	for i := 1; i < n; i++ {
		if v := prediction.AtVec(i); v > maxVal {
			maxVal = v
			maxIdx = i
		}
	}

	// Simply check if expectedResult has 1 at prediction's max index
	return expectedResult.AtVec(maxIdx) == 1
}
