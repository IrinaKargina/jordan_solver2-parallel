CC = gcc
CFLAGS = -O3 -Wall -Wextra -std=gnu99 -pthread -march=native
LDFLAGS = -pthread -lm

OBJS = main_2.o matrix_2.o solve_2.o
TARGET = a.out

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $(TARGET) $(LDFLAGS)

main_2.o: main_2.c matrix_2.h solve_2.h
	$(CC) $(CFLAGS) -c main_2.c

matrix_2.o: matrix_2.c matrix_2.h
	$(CC) $(CFLAGS) -c matrix_2.c

solve_2.o: solve_2.c solve_2.h
	$(CC) $(CFLAGS) -c solve_2.c

clean:
	rm -f *.o $(TARGET)

.PHONY: all clean
