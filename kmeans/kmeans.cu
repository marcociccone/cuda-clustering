#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>
#include <time.h>
#include <sys/time.h>
#include <math.h>
#include <float.h>

// OpenGL Graphics includes
#include <GL/glew.h>
#ifdef _WIN32
#include <GL/wglew.h>
#endif
#if defined(__APPLE__) || defined(__MACOSX)
#include <GLUT/glut.h>
#else
#include <GL/freeglut.h>
#endif

/*
 STEPS OF THE ALGORITHM:
 Step 1: Place randomly initial group centroids into the 2d space.
 Step 2: Assign each object to the group that has the closest centroid.
 Step 3: Recalculate the positions of the centroids.
 Step 4: If the positions of the centroids didn't change go to the next step, else go to Step 2.
 Step 5: End
 */

// Simple CUDA error-check macro (replacement for deprecated cutil)
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _err = (call);                                            \
        if (_err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_err));                                \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

// Constants -----------------------------------------------------------------

#define kWindowWidth    1024
#define kWindowHeight   720

#define XLucca 43.8
#define YLucca 10.5

#define XFirenze 43.7
#define YFirenze 11.2

#define offsetLongFirenze -1200.0
#define offsetLatFirenze  -300.0

#define offsetLongLucca -300.0
#define offsetLatLucca  300.0

#define THREADS_PER_BLOCK 512

typedef struct {
    float x;
    float y;
    int index_cluster;
} valpoint;

typedef struct {
    float x;
    float y;
    unsigned long numMembers;
} centroid;


static valpoint* h_idata;
static centroid* h_centroids;
static unsigned long numElements;
static unsigned long numClusters = 68;
static const char* input_file;
static const char* output_file = "output.txt";
static GLfloat* g_colorArray = NULL; // persistent color palette, generated once

// Function Prototypes -------------------------------------------------------

GLvoid InitGL(GLvoid);
GLvoid DrawGLScene(GLvoid);
GLvoid glCircle3f(GLfloat x, GLfloat y, GLfloat radius);


// InitGL -------------------------------------------------------------------

GLvoid InitGL(GLvoid)
{
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, kWindowWidth, kWindowHeight, 0, 0, 1);
    glDisable(GL_DEPTH_TEST);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}


// DrawGLScene --------------------------------------------------------------

GLvoid DrawGLScene(GLvoid)
{
    float XX = 0, YY = 0;
    float offsetLong = 0, offsetLat = 0;
    if (strstr(input_file, "firenze") != NULL) {
        XX = XFirenze;
        YY = YFirenze;
        offsetLong = offsetLongFirenze;
        offsetLat = offsetLatFirenze;
    }
    if (strstr(input_file, "lucca") != NULL) {
        XX = XLucca;
        YY = YLucca;
        offsetLong = offsetLongLucca;
        offsetLat = offsetLatLucca;
    }

    glTranslatef(0.375, 0.375, 0);
    glClear(GL_COLOR_BUFFER_BIT);

    GLfloat x1 = 0.0, y1 = 0.0;

    offsetLong = kWindowWidth * offsetLong / 1440;
    offsetLat = kWindowHeight * offsetLat / 900;

    // Draw all points. Hoist glBegin/glEnd out of the loop.
    glBegin(GL_POINTS);
    for (unsigned long i = 0; i < numElements; i++) {
        x1 = (h_idata[i].x - XX);
        y1 = (h_idata[i].y - YY);

        x1 = x1 * (kWindowWidth * 26000 / 1440) + offsetLong;
        y1 = y1 * (kWindowHeight * 13000 / 900) + offsetLat;

        int ci = h_idata[i].index_cluster;
        if (ci < 0) ci = 0;
        if (ci >= 256 * 256) ci = (256 * 256) - 1;
        glColor3f(g_colorArray[ci * 3 + 0],
                  g_colorArray[ci * 3 + 1],
                  g_colorArray[ci * 3 + 2]);
        glVertex2f(x1, y1);
    }
    glEnd();

    // draw the centroids
    for (unsigned long i = 0; i < numClusters; i++) {
        x1 = (h_centroids[i].x - XX);
        y1 = (h_centroids[i].y - YY);

        x1 = x1 * (kWindowWidth * 26000 / 1440) + offsetLong;
        y1 = y1 * (kWindowHeight * 13000 / 900) + offsetLat;
        glColor3f(g_colorArray[i * 3 + 0],
                  g_colorArray[i * 3 + 1],
                  g_colorArray[i * 3 + 2]);
        glCircle3f(x1, y1, 5.0);
    }

    glutSwapBuffers();
}

// OpenGL keyboard function
void keyboardFunc(unsigned char k, int, int)
{
    switch (k) {
        case '\033':
        case 'q':
        case 'Q':
            printf("Shutting down...\n");
            exit(EXIT_SUCCESS);
            break;
    }
}

// Assignment kernel: compute the closest centroid for each data point.
__global__ void AssignKernel(valpoint* g_idata, const centroid* g_centroids,
                             int numClusters, unsigned long numElements)
{
    unsigned long valindex = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;

    if (valindex < numElements) {
        int myCentroid = 0;
        float minDistance = FLT_MAX;

        float px = g_idata[valindex].x;
        float py = g_idata[valindex].y;

        for (int k = 0; k < numClusters; k++) {
            float dx = px - g_centroids[k].x;
            float dy = py - g_centroids[k].y;
            float d2 = dx * dx + dy * dy; // squared distance is monotonically equivalent
            if (d2 < minDistance) {
                minDistance = d2;
                myCentroid = k;
            }
        }

        g_idata[valindex].index_cluster = myCentroid;
    }
}

// Recalculation kernel: one thread per cluster, runs AFTER AssignKernel.
// Split into its own kernel to guarantee a global synchronization between the
// two phases (the previous implementation had a cross-block race using only
// __syncthreads()).
__global__ void RecalcCentroidsKernel(const valpoint* g_idata,
                                      centroid* g_centroids,
                                      int numClusters,
                                      unsigned long numElements)
{
    int cidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cidx < numClusters) {
        float X_sum = 0.0f, Y_sum = 0.0f;
        unsigned long count = 0;

        for (unsigned long i = 0; i < numElements; i++) {
            if (g_idata[i].index_cluster == cidx) {
                X_sum += g_idata[i].x;
                Y_sum += g_idata[i].y;
                count++;
            }
        }
        if (count > 0) {
            g_centroids[cidx].x = X_sum / (float)count;
            g_centroids[cidx].y = Y_sum / (float)count;
        }
        g_centroids[cidx].numMembers = count;
    }
}


GLvoid glCircle3f(GLfloat x, GLfloat y, GLfloat radius)
{
    float angle;
    glLineWidth(1.0f);
    glBegin(GL_LINE_LOOP);
    for (int i = 0; i < 100; i++) {
        angle = i * 2 * M_PI / 100;
        glVertex2f(x + (cos(angle) * radius), y + (sin(angle) * radius));
    }
    glEnd();
}


int main(int argc, char** argv)
{
    if (argc != 3) {
        printf("params : nameinputfile NumKluster\n");
        return 1;
    }

    long requestedClusters = atol(argv[2]);
    if (requestedClusters < 1) {
        printf("Il valore di k deve essere un intero maggiore di 1, verra' utilizzato il default 68\n");
        numClusters = 68;
    } else {
        numClusters = (unsigned long)requestedClusters;
    }

    input_file = argv[1];

    unsigned int mem_size;
    float gridDimension = 0;
    valpoint *d_idata = NULL;
    centroid *d_centroids = NULL;

    float changes = 0, change;
    unsigned long i = 0;

    timeval start;
    gettimeofday(&start, NULL);

    // Initialize CUDA device
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        fprintf(stderr, "No CUDA devices found.\n");
        return -1;
    }
    CUDA_CHECK(cudaSetDevice(0));

    /***************************************************/
    // initialize the memory reading from text file
    char linefix[256];
    char urlbuf[256]; // dedicated buffer for the HTTP URL field
    FILE *inFilePtr = fopen(input_file, "r");

    if (inFilePtr == NULL) {
        printf("Failed to open file %s\n", input_file);
        return -1;
    }
    // calculate number of points from text file
    numElements = 0;
    while (fgets(linefix, sizeof linefix, inFilePtr) != NULL) {
        numElements++;
    }

    mem_size = numElements * sizeof(valpoint);

    // allocate host memory
    h_idata = (valpoint*)malloc(mem_size);
    h_centroids = (centroid*)malloc(numClusters * sizeof(centroid));
    if (!h_idata || !h_centroids) {
        fprintf(stderr, "Failed to allocate host buffers\n");
        return -1;
    }
    /***************************************************/


    /***************************************************/
    rewind(inFilePtr);
    for (i = 0; i < numElements; i++) {
        if (fscanf(inFilePtr, "%f", &h_idata[i].x) != 1) break;
        if (fscanf(inFilePtr, "%f", &h_idata[i].y) != 1) break;
        // read image HTTP field into a real buffer (the previous code passed
        // &line, a char**, which corrupted the stack).
        if (fscanf(inFilePtr, "%255s", urlbuf) != 1) break;

        h_idata[i].index_cluster = -1;
    }
    fclose(inFilePtr);
    /***************************************************/


    /***************************************************/
    srand(time(NULL));
    for (i = 0; i < numClusters; ++i) {
        int randomIndex = rand() % numElements;
        h_centroids[i].x = h_idata[randomIndex].x;
        h_centroids[i].y = h_idata[randomIndex].y;
        h_centroids[i].numMembers = 0;
    }
    /***************************************************/

    // Allocate device memory ONCE (was being re-allocated every iteration).
    CUDA_CHECK(cudaMalloc((void**)&d_idata, mem_size));
    CUDA_CHECK(cudaMalloc((void**)&d_centroids, sizeof(centroid) * numClusters));

    // Upload data once, centroids each iteration
    CUDA_CHECK(cudaMemcpy(d_idata, h_idata, mem_size, cudaMemcpyHostToDevice));

    // Persistent output buffer for centroids
    centroid* h_ocentroids = (centroid*)malloc(numClusters * sizeof(centroid));
    if (!h_ocentroids) {
        fprintf(stderr, "Failed to allocate h_ocentroids\n");
        return -1;
    }

    int iteration = 1;
    const int maxIterations = 100;
    while (iteration <= maxIterations) {
        CUDA_CHECK(cudaMemcpy(d_centroids, h_centroids,
                              sizeof(centroid) * numClusters,
                              cudaMemcpyHostToDevice));

        gridDimension = (float)numElements / THREADS_PER_BLOCK;

        dim3 grid((unsigned int)ceil(gridDimension), 1);
        dim3 threads(THREADS_PER_BLOCK, 1, 1);

        // 1) Assignment step
        AssignKernel<<<grid, threads>>>(d_idata, d_centroids,
                                        (int)numClusters, numElements);
        CUDA_CHECK(cudaGetLastError());

        // 2) Centroid recalculation step -- separate launch guarantees global
        // synchronization between the two phases.
        dim3 recalcGrid((unsigned int)((numClusters + 127) / 128), 1);
        dim3 recalcThreads(128, 1, 1);
        RecalcCentroidsKernel<<<recalcGrid, recalcThreads>>>(
            d_idata, d_centroids, (int)numClusters, numElements);
        CUDA_CHECK(cudaGetLastError());

        // copy results from device to host
        CUDA_CHECK(cudaMemcpy(h_ocentroids, d_centroids,
                              sizeof(centroid) * numClusters,
                              cudaMemcpyDeviceToHost));

        change = 0.0f;
        changes = 0.0f;
        for (i = 0; i < numClusters; ++i) {
            float dx = h_centroids[i].x - h_ocentroids[i].x;
            float dy = h_centroids[i].y - h_ocentroids[i].y;
            change = sqrtf(dx * dx + dy * dy);
            changes += change;
        }

        // swap: use new centroids for next iteration (no leak, reuse buffers)
        centroid* tmp = h_centroids;
        h_centroids = h_ocentroids;
        h_ocentroids = tmp;

        if (changes < 0.01f)
            break;
        iteration++;
    }

    // Pull the final cluster assignments back to host.
    CUDA_CHECK(cudaMemcpy(h_idata, d_idata, mem_size, cudaMemcpyDeviceToHost));

    free(h_ocentroids);
    CUDA_CHECK(cudaFree(d_idata));
    CUDA_CHECK(cudaFree(d_centroids));

    timeval end;
    gettimeofday(&end, NULL);
    double elapsed = end.tv_sec + end.tv_usec / 1000000.0 - start.tv_sec - start.tv_usec / 1000000.0;

    printf("Time elapsed : %f \n", elapsed);
    printf("Iterations : %i \n", iteration);


    FILE *fp = fopen(output_file, "w");
    if (fp) {
        for (i = 0; i < numElements; i++) {
            fprintf(fp, "value %f   %f  Cluster %i  \n",
                    h_idata[i].x, h_idata[i].y, h_idata[i].index_cluster);
        }
        fclose(fp);
    }

    // Pre-generate a stable color palette once (was regenerated per frame).
    g_colorArray = (GLfloat*)malloc(256 * 256 * 3 * sizeof(GLfloat));
    srand(time(NULL));
    for (int z = 0; z < 256 * 256; z++) {
        g_colorArray[z * 3 + 0] = (rand() % 255) / 255.0f;
        g_colorArray[z * 3 + 1] = (rand() % 255) / 255.0f;
        g_colorArray[z * 3 + 2] = (rand() % 255) / 255.0f;
    }

    // Skip the GUI when the environment asks us to (useful for CI/headless).
    if (getenv("NO_GL") != NULL) {
        free(h_idata);
        free(h_centroids);
        free(g_colorArray);
        return 0;
    }

    printf("Starting GLUT main loop...\n");
    printf("\nPress [q] to exit\n\n");

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
    glutInitWindowSize(kWindowWidth, kWindowHeight);
    glutInitWindowPosition(100, 100);
    glutCreateWindow(argv[0]);

    InitGL();

    glutDisplayFunc(DrawGLScene);
    glutKeyboardFunc(keyboardFunc);

    glutMainLoop();

    // cleanup memory
    free(h_idata);
    free(h_centroids);
    free(g_colorArray);
    return 0;
}
