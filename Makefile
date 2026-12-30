CXX = g++
CXXFLAGS = -Wall -Wextra -Werror -std=c++17 -O3 -fno-math-errno -pthread -Isrc

ANALYZER = my_torch_analyzer
GENERATOR = my_torch_generator
BENCHMARK = my_torch_benchmark
TUNER = my_torch_tuner

SRC = src/nn/Layer.cpp \
      src/nn/Loss.cpp \
      src/nn/Network.cpp \
      src/nn/Trainer.cpp \
      src/io/ModelIO.cpp \
      src/io/Config.cpp \
      src/chess/Chess.cpp

ANALYZER_SRC = src/analyzer/main.cpp
GENERATOR_SRC = src/generator/main.cpp
BENCHMARK_SRC = src/benchmark/main.cpp
TUNER_SRC = src/tuner/main.cpp \
            src/tuner/HyperParams.cpp \
            src/tuner/RandomSearch.cpp \
            src/tuner/SearchSpace.cpp

OBJ = $(SRC:.cpp=.o)
ANALYZER_OBJ = $(ANALYZER_SRC:.cpp=.o)
GENERATOR_OBJ = $(GENERATOR_SRC:.cpp=.o)
BENCHMARK_OBJ = $(BENCHMARK_SRC:.cpp=.o)
TUNER_OBJ = $(TUNER_SRC:.cpp=.o)

all: $(ANALYZER) $(GENERATOR) $(BENCHMARK) $(TUNER)

$(ANALYZER): $(OBJ) $(ANALYZER_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(GENERATOR): $(OBJ) $(GENERATOR_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BENCHMARK): $(OBJ) $(BENCHMARK_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(TUNER): $(OBJ) $(TUNER_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

%.o: %.cpp $(wildcard src/*/*.hpp)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) $(ANALYZER_OBJ) $(GENERATOR_OBJ) $(BENCHMARK_OBJ) $(TUNER_OBJ)

fclean: clean
	rm -f $(ANALYZER) $(GENERATOR) $(BENCHMARK) $(TUNER)

re: fclean all

.PHONY: all clean fclean re
