#pragma once

#include <algorithm>
#include <cstddef>
#include <source_location>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "core/builtin.hpp"

// minimal alternative to thrust::device_vector

namespace stardust {

    template<class Element>
    class device_buffer {

            static_assert(std::is_trivially_copyable_v<Element>, "WARNING: Elements must be trivally copyable.");

        public:

            device_buffer() = default;

            device_buffer(size_t n_elements, cudaStream_t stream) { resize(n_elements, stream);}

            ~device_buffer() { release(); }

            device_buffer(const device_buffer&) = delete;
            device_buffer& operator=(const device_buffer&) = delete;

            device_buffer(device_buffer&& other) noexcept { transfer_ownership(other); }

            device_buffer& operator=(device_buffer&& other) noexcept {
                if (this != &other) {
                    release();
                    transfer_ownership(other);
                }
                return *this;
            }

            // grow by 1.5x
            void resize(size_t n_elements, cudaStream_t stream) {
                bind_stream(stream);
                if (n_elements > capacity_) {
                    reallocate(std::max(n_elements, capacity_ + capacity_ / 2), true);
                }
                size_ = n_elements;
            }

            void resize_discard(size_t n_elements, cudaStream_t stream) {
                bind_stream(stream);
                if (n_elements > capacity_) {
                    reallocate(std::max(n_elements, capacity_ + capacity_ / 2), false);
                }
                size_ = n_elements;
            }

            void reserve(size_t n_elements, cudaStream_t stream) {
                bind_stream(stream);
                if (n_elements > capacity_) {
                    reallocate(n_elements, true);
                }
            }

            void copy_from_host(const std::vector<Element>& host_vector, cudaStream_t stream, size_t offset = 0) {
                resize(offset + host_vector.size(), stream);
                if (!host_vector.empty())
                    CUDA_CHECK(cudaMemcpyAsync(data_ + offset, host_vector.data(), host_vector.size() * sizeof(Element), cudaMemcpyHostToDevice, stream_));
            }

            void copy_to_host(std::vector<Element>& host_vector, cudaStream_t stream) const {
                host_vector.resize(size_);
                if (size_ > 0) 
                    CUDA_CHECK(cudaMemcpyAsync(host_vector.data(), data_, size_ * sizeof(Element), cudaMemcpyDeviceToHost, stream_));
            }

            void copy_to_host(std::vector<Element>& host_vector) const {
                copy_to_host(host_vector, stream_);
            }

            std::vector<Element> to_vector() const {
                std::vector<Element> host_vector;
                copy_to_host(host_vector);
                return host_vector;
            }

            void zero(size_t offset = 0) {
                if (offset < size_) 
                    CUDA_CHECK(cudaMemsetAsync(data_ + offset, 0, (size_ - offset) * sizeof(Element), stream_));
            }

            void clear() { size_ = 0; }

            Element* data() { return data_; }
            const Element* data() const { return data_; }
            size_t size() const { return size_; }
            size_t capacity() const { return capacity_; }
            bool empty() const { return size_ == 0; }
            cudaStream_t stream() const { return stream_; }

        private:

            Element* data_ = nullptr;
            size_t size_ = 0;
            size_t capacity_ = 0;
            cudaStream_t stream_ = 0;

            void bind_stream(cudaStream_t stream) {
                if (data_ == nullptr) {
                    stream_ = stream;
                    return;
                }
                if (stream != stream_) {
                    throw std::runtime_error("Cannot bind a different stream after initial allocation.");
                }
            }

            void reallocate(size_t new_capacity, bool preserve_contents) {
                Element* new_data = nullptr;
                CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&new_data), new_capacity * sizeof(Element), stream_));
                if (preserve_contents && size_ > 0)
                    CUDA_CHECK(cudaMemcpyAsync(new_data, data_, size_ * sizeof(Element), cudaMemcpyDeviceToDevice, stream_));
                release();
                data_ = new_data;
                capacity_ = new_capacity;  
            }

            void release() {
                if (data_) 
                    cudaFreeAsync(data_, stream_);
                data_ = nullptr;
                capacity_ = 0;
            }

            void transfer_ownership(device_buffer&& other) {
                data_ = other.data_;
                size_ = other.size_;
                capacity_ = other.capacity_;
                stream_ = other.stream_;
                other.data_ = nullptr;
                other.size_ = 0;
                other.capacity_ = 0;
                other.stream_ = 0;
            }

    };

}