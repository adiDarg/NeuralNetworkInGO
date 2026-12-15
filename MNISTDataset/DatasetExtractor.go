package MNISTDataset

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"gonum.org/v1/gonum/mat"
)

type MNISTDataset struct {
	TrainLabels []mat.MutableVector
	TrainImages []mat.MutableVector
	TestLabels  []mat.MutableVector
	TestImages  []mat.MutableVector
}

func NewMNISTDataset() *MNISTDataset {
	return &MNISTDataset{
		TrainLabels: nil,
		TrainImages: nil,
		TestLabels:  nil,
		TestImages:  nil,
	}
}

func (self *MNISTDataset) ExtractFromDataset() error {
	dir, err := os.Getwd()
	if err != nil {
		return err
	}
	path := filepath.Join(dir, "MNISTDataset", "data")

	self.TrainLabels, err = self.extractLabelsFile(filepath.Join(path, "train-labels.idx1-ubyte"))
	if err != nil {
		return err
	}
	self.TrainImages, err = self.extractImagesFile(filepath.Join(path, "train-images.idx3-ubyte"))
	if err != nil {
		return err
	}
	self.TestLabels, err = self.extractLabelsFile(filepath.Join(path, "t10k-labels.idx1-ubyte"))
	if err != nil {
		return err
	}
	self.TestImages, err = self.extractImagesFile(filepath.Join(path, "t10k-images.idx3-ubyte"))
	if err != nil {
		return err
	}

	return nil
}
func (self *MNISTDataset) extractLabelsFile(path string) ([]mat.MutableVector, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func(file *os.File) {
		err := file.Close()
		if err != nil {
			fmt.Println(err)
		}
	}(file)
	// Verify magic number to ensure file is read correctly
	magic, err := readFromFile[int32](file)
	if err != nil {
		return nil, err
	}
	if magic != 2049 {
		return nil, errors.New(fmt.Sprintf("Expected 2049 but got %v from %v file.getName()", magic, file.Name()))
	}
	// Extract dataset size (number of labels)
	size, err := readFromFile[int32](file)
	if err != nil {
		return nil, err
	}
	if size < 0 {
		return nil, fmt.Errorf("invalid label count %d in %s", size, file.Name())
	}

	raw, err := io.ReadAll(file)
	if err != nil {
		return nil, err
	}
	if len(raw) < int(size) {
		return nil, fmt.Errorf("not enough label data in %s: got %d bytes, want %d", file.Name(), len(raw), size)
	}

	var labels []mat.MutableVector = make([]mat.MutableVector, size)
	for i := 0; i < int(size); i++ {
		labels[i] = mat.NewVecDense(10, nil)
		labels[i].SetVec(int(raw[i]), 1)
	}
	return labels, nil
}
func (self *MNISTDataset) extractImagesFile(path string) ([]mat.MutableVector, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	// Verify magic number to ensure file is read correctly
	magic, err := readFromFile[int32](file)
	if err != nil {
		return nil, err
	}
	if magic != 2051 {
		return nil, errors.New(fmt.Sprintf("Expected 2051 but got %v from %v file.getName()", magic, file.Name()))
	}
	// Extract dataset size (number of labels)
	size, err := readFromFile[int32](file)
	if err != nil {
		return nil, err
	}
	cols, err := readFromFile[int32](file)
	if err != nil {
		return nil, err
	}
	rows, err := readFromFile[int32](file)
	if err != nil {
		return nil, err
	}

	raw, err := io.ReadAll(file)
	if err != nil {
		return nil, err
	}
	var images []mat.MutableVector = make([]mat.MutableVector, size)
	var offset int = 0
	var skipSize int = int(rows * cols)
	for i := 0; i < int(size); i++ {
		images[i] = mat.NewVecDense(skipSize, nil)
		for j := range skipSize {
			images[i].SetVec(j, float64(raw[offset+j])/255.0)
		}
		offset += skipSize
	}

	return images, nil
}

type BinaryReadable interface {
	~int32 | ~byte
}

func readFromFile[T BinaryReadable](file *os.File) (T, error) {
	var zero, value T
	err := binary.Read(file, binary.BigEndian, &value)
	if err != nil {
		return zero, err
	}
	return value, nil
}
