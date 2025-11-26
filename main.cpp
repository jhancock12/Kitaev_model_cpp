#include <iostream>
#include <vector>
#include <random>
#include <cassert>
#include <cmath>
#include <Eigen/Sparse>
#include <Eigen/Dense>

using complex_matrix = Eigen::SparseMatrix<std::complex<double>>;

std::vector<double> linspace(double start, double end, int num) {
    std::vector<double> linspaced;
    if (num == 0) {
        return linspaced;
    }
    if (num == 1) {
        linspaced.push_back(start);
        return linspaced;
    }
    if (end < start){
        assert("Start must be before end");
    }
    double delta = (end - start) / (num - 1);
    for (int i = 0; i < num - 1; ++i) {
        linspaced.push_back(start + delta * i);
    }
    linspaced.push_back(end);
    return linspaced;
}

complex_matrix kron(complex_matrix A, complex_matrix B) {
    typedef Eigen::Triplet<std::complex<double>> T;
    std::vector<T> triplets;

    for (int kA = 0; kA < A.outerSize(); ++kA) {
        for (complex_matrix::InnerIterator itA(A,kA); itA; ++itA) {
            for (int kB = 0; kB < B.outerSize(); ++kB) {
                for (complex_matrix::InnerIterator itB(B,kB); itB; ++itB) {
                    int row = itA.row()*B.rows() + itB.row();
                    int col = itA.col()*B.cols() + itB.col();
                    triplets.push_back(T(row, col, itA.value()*itB.value()));
                }
            }
        }
    }

    complex_matrix C(A.rows()*B.rows(), A.cols()*B.cols());
    C.setFromTriplets(triplets.begin(), triplets.end());
    return C;
}

complex_matrix build_hermitian_hamiltonian(int L_x, int L_y, double J_x, double J_y, double J_z){
    complex_matrix I(2, 2);
    complex_matrix X(2, 2);
    complex_matrix Y(2, 2);
    complex_matrix Z(2, 2);

    I.insert(0, 0) = 1.0; I.insert(1, 1) = 1.0;
    X.insert(0, 1) = 1.0; X.insert(1, 0) = 1.0;

    Y.insert(0, 1) = -std::complex<double>(0, 1);
    Y.insert(1, 0) = std::complex<double>(0, 1);

    Z.insert(0, 0) = 1.0; Z.insert(1, 1) = -1.0;

    complex_matrix H_total = complex_matrix(pow(2,2 * L_x * L_y), pow(2, 2 * L_x * L_y));
    for (int i = 1; i < L_x + 1; ++i){
        for (int j = 1; j < L_y + 1; ++j){
            std::vector<complex_matrix> matrix_vector_X(2 * L_x * L_y, I);
            std::vector<complex_matrix> matrix_vector_Y(2 * L_x * L_y, I);
            std::vector<complex_matrix> matrix_vector_Z(2 * L_x * L_y, I);
            complex_matrix H_temp_X(1, 1);
            complex_matrix H_temp_Y(1, 1);
            complex_matrix H_temp_Z(1, 1);
            H_temp_X.insert(0, 0) = 1;
            H_temp_Y.insert(0, 0) = 1;
            H_temp_Z.insert(0, 0) = 1;
            
            int idx_A = 2 * ((i - 1) * L_y + (j - 1)) + 1;
            int idx_B = 2 * ((i - 1) * L_y + (j - 1)) + 2;
            int i_prev = (i > 1) ? i - 1 : L_x;
            int j_next = (j < L_y) ? j + 1 : 1;
            int idx_B_y = 2 * ((i - 1) * L_y + (j_next - 1)) + 2;
            int idx_B_z = 2 * ((i_prev - 1) * L_y + (j - 1)) + 2;

            matrix_vector_X[idx_A - 1] = X;
            matrix_vector_X[idx_B - 1] = X;
            matrix_vector_Y[idx_A - 1] = Y;
            matrix_vector_Y[idx_B_y - 1] = Y;
            matrix_vector_Z[idx_A - 1] = Z;
            matrix_vector_Z[idx_B_z - 1] = Z;

            for (auto M_X : matrix_vector_X){
                H_temp_X = kron(M_X, H_temp_X);
            }
            for (auto M_Y : matrix_vector_Y){
                H_temp_Y = kron(M_Y, H_temp_Y);
            }
            for (auto M_Z : matrix_vector_Z){
                H_temp_Z = kron(M_Z, H_temp_Z);
            }
            H_total += J_x*H_temp_X;
            H_total += J_y*H_temp_X;
            H_total += J_z*H_temp_X;
        }
    }
    return H_total;
    
}

complex_matrix build_non_hermitian_hamiltonian(int L_x, int L_y, double J_x, double J_y, double J_z, 
                                                                          double real_field, double complex_field){
    complex_matrix I(2, 2);
    complex_matrix X(2, 2);
    complex_matrix Y(2, 2);
    complex_matrix Z(2, 2);

    I.insert(0, 0) = 1.0; I.insert(1, 1) = 1.0;
    X.insert(0, 1) = 1.0; X.insert(1, 0) = 1.0;

    Y.insert(0, 1) = -std::complex<double>(0, 1);
    Y.insert(1, 0) = std::complex<double>(0, 1);

    Z.insert(0, 0) = 1.0; Z.insert(1, 1) = -1.0;

    complex_matrix H_total = complex_matrix(pow(2,2 * L_x * L_y), pow(2,2 * L_x * L_y));
    H_total = build_hermitian_hamiltonian(L_x, L_y, J_x, J_y, J_z);
    std::complex<double> field(real_field, complex_field);

    for (int i = 0; i < 2 * L_x * L_y; ++i){
        std::vector<complex_matrix> matrix_vector_X(2 * L_x * L_y, I);
        std::vector<complex_matrix> matrix_vector_Y(2 * L_x * L_y, I);
        std::vector<complex_matrix> matrix_vector_Z(2 * L_x * L_y, I);
        complex_matrix H_temp_X(1, 1);
        complex_matrix H_temp_Y(1, 1);
        complex_matrix H_temp_Z(1, 1);
        
        matrix_vector_X[i] = X;
        matrix_vector_Y[i] = Y;
        matrix_vector_Z[i] = Z;
        for (auto M_X : matrix_vector_X){
            H_temp_X = kron(M_X, H_temp_X);
        }
        for (auto M_Y : matrix_vector_Y){
            H_temp_Y = kron(M_Y, H_temp_Y);
        }
        for (auto M_Z : matrix_vector_Z){
            H_temp_Z = kron(M_Z, H_temp_Z);
        }

        H_total += real_field*H_temp_X;
        H_total += real_field*H_temp_Y;
        H_total += field*H_temp_Z;
    } 
    return H_total;
}




int main()
{
    std::cout << "Running (non-Herm.) Kitaev model" << std::endl;

    int L_x = 1;
    int L_y = 1;

    // Now need to modify the Hamiltonian to be the Kitaev model, and moreover the PT-symmetric Kitaev

    double J_x = 1.0;
    double J_y = 1.0;
    double J_z = 1.0;
    double real_field = 1.0;
    double complex_field = 1.0;
    
    //complex_matrix H = build_hermitian_hamiltonian(L_x, L_y, J_x, J_y, J_z);
    complex_matrix H = build_non_hermitian_hamiltonian(L_x, L_y, J_x, J_y, J_z, real_field, complex_field);

    Eigen::MatrixXcd H_dense = H;

    Eigen::ComplexEigenSolver<Eigen::MatrixXcd> solver(H_dense);

    std::complex<double> ground_energy = solver.eigenvalues()(0);
    Eigen::VectorXcd ground_state = solver.eigenvectors().col(0);

    std::cout << "Ground state energy: " << ground_energy << "\n";
    std::cout << "Ground state vector:\n" << ground_state.transpose() << "\n";
    std::cout << "Done" << std::endl;
}




