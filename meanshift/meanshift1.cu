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
#define MaxIterations   50
#define Bandwidth       0.003
#define Granularity     512
#define THREADS_PER_BLOCK 256

#define XLucca 43.8
#define YLucca 10.5

#define XFirenze 43.7
#define YFirenze 11.2

#define offsetLongFirenze -1200.0
#define offsetLatFirenze  -300.0

#define offsetLongLucca -300.0
#define offsetLatLucca  300.0

typedef struct {
    float x;
    float y;
    int index_cluster;
    int start;
    int end;
} valpoint;

typedef struct {
    float x;
    float y;
    unsigned long numMembers;
    float meanshift;
} centroid;


static valpoint* h_idata;
static centroid* h_centroids;
static unsigned long numElements;
static unsigned long numClusters;
static double H;
static const char* input_file;
static const char* output_file = "output.txt";
static GLfloat* g_colorArray = NULL;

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

__device__ float Similarity(float x, float y)
{
    float d = x - y;
    return expf(-(d * d));
}

__global__ void MeanShiftKernel(const valpoint* g_idata, centroid* g_centroids,
                                int numClusters, unsigned long numElements,
                                int nk, float H)
{
    // Correct linear thread index: was using a broken formula
    // (blockIdx.x*256 + blockIdx.y*2 + threadIdx.x) where blockIdx.y*2
    // collided with threadIdx.x range [0..255].
    unsigned long threadLocal =
        (unsigned long)blockIdx.y * gridDim.x * blockDim.x +
        (unsigned long)blockIdx.x * blockDim.x +
        threadIdx.x;
    unsigned long valindex = threadLocal + (unsigned long)Granularity * nk;

    if (valindex < numElements) {
        int iterations = 0;
        float euclideDistance;
        float meanshift = FLT_MAX;
        float X_sumNum = 0, Y_sumNum = 0, X_sumDenum = 0, Y_sumDenum = 0;

        // initial point
        float Mx = g_idata[valindex].x;
        float My = g_idata[valindex].y;

        int start = g_idata[valindex].start;
        int end = g_idata[valindex].end;

        while (meanshift > 0.0001f && iterations < MaxIterations) {
            X_sumNum = 0;
            Y_sumNum = 0;
            X_sumDenum = 0;
            Y_sumDenum = 0;

            // y-window already restricted to [start, end)
            for (int k = start; k < end; k++) {
                float gx = g_idata[k].x;
                float gy = g_idata[k].y;
                float dx = Mx - gx;
                float dy = My - gy;
                float d2 = dx * dx + dy * dy;
                if (d2 < H * H) {
                    float sx = Similarity(gx, Mx);
                    float sy = Similarity(gy, My);
                    X_sumNum += sx * gx;
                    X_sumDenum += sx;
                    Y_sumNum += sy * gy;
                    Y_sumDenum += sy;
                }
            }

            float Mnx = (X_sumDenum != 0.0f) ? (X_sumNum / X_sumDenum) : Mx;
            float Mny = (Y_sumDenum != 0.0f) ? (Y_sumNum / Y_sumDenum) : My;

            float dxm = Mnx - Mx;
            float dym = Mny - My;
            meanshift = sqrtf(dxm * dxm + dym * dym);

            Mx = Mnx;
            My = Mny;
            iterations++;
        }

        g_centroids[valindex].x = Mx;
        g_centroids[valindex].y = My;
        g_centroids[valindex].numMembers = iterations;
        g_centroids[valindex].meanshift = meanshift;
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


int compare(const void* p1, const void* p2)
{
    const valpoint *ip1 = (const valpoint *)p1;
    const valpoint *ip2 = (const valpoint *)p2;

    if (ip1->y > ip2->y)
        return 1;
    else if (ip1->y < ip2->y)
        return -1;
    else
        return 0;
}


int main(int argc, char** argv)
{

    if (argc != 3) {
        printf("params : nameinputfile H\n");
        return 1;
    }

    input_file = argv[1];
    H = atof(argv[2]);

    if (H < 0.001 || H > 0.008) {
        printf("Il valore di H scelto deve essere compreso fra 0.001 e 0.008. "
               "Verra' utilizzato il valore di default %f\n", (double)Bandwidth);
        H = Bandwidth;
    }

    unsigned int mem_size;
    float gridDimension = 0;
    unsigned long i = 0;

    timeval start;
    gettimeofday(&start, NULL);

    valpoint *d_idata = NULL;
    centroid *d_centroids = NULL;
    valpoint *h_odata = NULL;
    centroid *h_ocentroids = NULL;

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
    char urlbuf[256];
    FILE *inFilePtr = fopen(input_file, "r");

    if (inFilePtr == NULL) {
        printf("Failed to open file %s\n", input_file);
        return -1;
    }

    numElements = 0;
    while (fgets(linefix, sizeof linefix, inFilePtr) != NULL) {
        numElements++;
    }
    mem_size = numElements * sizeof(valpoint);

    // allocate host memory
    h_idata = (valpoint*)malloc(mem_size);
    h_centroids = (centroid*)malloc(numElements * sizeof(centroid));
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
        // read HTTP URL into a real buffer (was passing &line, a char**)
        if (fscanf(inFilePtr, "%255s", urlbuf) != 1) break;

        h_idata[i].index_cluster = -1;
        h_idata[i].start = 0;
        h_idata[i].end = 0;
    }
    fclose(inFilePtr);

    // sort the points by y
    qsort(h_idata, numElements, sizeof(valpoint), compare);

    // de-duplicate. Previous version was off-by-one and lost the first point.
    valpoint *distinctval = (valpoint*)malloc(mem_size);
    if (!distinctval) { fprintf(stderr, "alloc fail\n"); return -1; }

    unsigned long numElementsDistinct = 0;
    if (numElements > 0) {
        distinctval[0] = h_idata[0];
        numElementsDistinct = 1;
        for (i = 1; i < numElements; i++) {
            if (!(h_idata[i - 1].x == h_idata[i].x && h_idata[i - 1].y == h_idata[i].y)) {
                distinctval[numElementsDistinct] = h_idata[i];
                numElementsDistinct++;
            }
        }
    }

    // pick a window of values: only those with |y_j - y_i| <= H.
    // The x filter is applied inside the kernel via the circle-of-radius-H test.
    int k;
    for (i = 0; i < numElementsDistinct; i++) {
        // default: no lower bound found => window starts at 0
        distinctval[i].start = 0;
        k = (int)i;
        while (k > 0) {
            if (distinctval[i].y - distinctval[k].y > H) {
                distinctval[i].start = k;
                break;
            }
            k--;
        }

        // default: no upper bound found => window ends at numElementsDistinct
        distinctval[i].end = (int)numElementsDistinct;
        k = (int)i;
        while (k < (int)numElementsDistinct) {
            if (distinctval[k].y - distinctval[i].y > H) {
                distinctval[i].end = k;
                break;
            }
            k++;
        }
    }


    free(h_idata);
    h_idata = distinctval;
    numElements = numElementsDistinct;
    mem_size = numElements * sizeof(valpoint);

    // Reallocate h_centroids with the right type size.
    free(h_centroids);
    h_centroids = (centroid*)malloc(numElements * sizeof(centroid));
    if (!h_centroids) { fprintf(stderr, "alloc fail\n"); return -1; }

    /***************************************************/

    // Allocate device memory ONCE and upload the static input data once.
    CUDA_CHECK(cudaMalloc((void**)&d_idata, mem_size));
    CUDA_CHECK(cudaMemcpy(d_idata, h_idata, mem_size, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc((void**)&d_centroids, numElements * sizeof(centroid)));
    CUDA_CHECK(cudaMemcpy(d_centroids, h_centroids,
                          numElements * sizeof(centroid),
                          cudaMemcpyHostToDevice));

    h_ocentroids = (centroid*)malloc(numElements * sizeof(centroid));
    if (!h_ocentroids) { fprintf(stderr, "alloc fail\n"); return -1; }

    int nKernel = (int)(ceilf((float)numElements / Granularity)) + 1;
    for (int nk = 0; nk < nKernel; nk++) {

        gridDimension = (float)Granularity / THREADS_PER_BLOCK;
        dim3 grid((unsigned int)ceilf(gridDimension), 2);
        dim3 threads(THREADS_PER_BLOCK, 1, 1);

        MeanShiftKernel<<<grid, threads>>>(d_idata, d_centroids,
                                           (int)numClusters, numElements,
                                           nk, (float)H);
        CUDA_CHECK(cudaGetLastError());
    }

    // Single copy-back after all kernel launches.
    CUDA_CHECK(cudaMemcpy(h_ocentroids, d_centroids,
                          numElements * sizeof(centroid),
                          cudaMemcpyDeviceToHost));

    h_odata = (valpoint*)malloc(mem_size);
    if (!h_odata) { fprintf(stderr, "alloc fail\n"); return -1; }
    memcpy(h_odata, h_idata, mem_size);

    CUDA_CHECK(cudaFree(d_idata));
    CUDA_CHECK(cudaFree(d_centroids));

    centroid* temp_ocentroids = (centroid*)malloc(numElements * sizeof(centroid));
    if (!temp_ocentroids) { fprintf(stderr, "alloc fail\n"); return -1; }
    numClusters = 0;
    bool found;
    float euclideDistance;
    float euclideDistance_old;
    unsigned long j;
    for (i = 0; i < numElements; i++) {
        found = false;
        euclideDistance_old = FLT_MAX;
        int best_j = -1;
        for (j = 0; j < numClusters; j++) {
            float dxe = h_ocentroids[i].x - temp_ocentroids[j].x;
            float dye = h_ocentroids[i].y - temp_ocentroids[j].y;
            euclideDistance = sqrtf(dxe * dxe + dye * dye);
            if (euclideDistance < 0.005f) {
                if (euclideDistance < euclideDistance_old) {
                    euclideDistance_old = euclideDistance;
                    best_j = (int)j;
                    found = true;
                }
            }
        }
        if (found) {
            h_odata[i].index_cluster = best_j;
        } else {
            temp_ocentroids[numClusters].x = h_ocentroids[i].x;
            temp_ocentroids[numClusters].y = h_ocentroids[i].y;
            h_odata[i].index_cluster = (int)numClusters;
            numClusters++;
        }
    }
    printf("numClusters : %lu \n", numClusters);

    free(h_idata);
    free(h_centroids);
    free(h_ocentroids);
    h_idata = h_odata;
    h_centroids = temp_ocentroids;


    timeval end;
    gettimeofday(&end, NULL);
    double elapsed = end.tv_sec + end.tv_usec / 1000000.0 - start.tv_sec - start.tv_usec / 1000000.0;

    printf("Time elapsed : %f \n", elapsed);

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

    free(h_idata);
    free(h_centroids);
    free(g_colorArray);
    return 0;
}
