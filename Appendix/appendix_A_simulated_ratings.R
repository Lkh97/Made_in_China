library(tidyverse)
library(lsa)

abs_cos_close <- c()
abs_cos_far <- c()
norm_cos_close <- c()
norm_cos_far <- c()

set.seed(123)

for (i in 1:1000) {
  
  ratings <- rnorm(36, mean = 4, sd = 0.5)
  
  ratings <- ifelse(ratings > 5, 5, ifelse(ratings < 3, 3, ratings))
  
  ratings_close <- ratings -1
  
  ratings_far <- ratings - 2
  
  abs_cos_close <- append(abs_cos_close, cosine(ratings, ratings_close)[1])
  
  abs_cos_far <- append(abs_cos_far, cosine(ratings, ratings_far)[1])
  
  norm_cos_close <- append(norm_cos_close, cosine(as.numeric(scale(ratings)), 
                                                  as.numeric(scale(ratings_close)))[1])
  
  norm_cos_far <- append(norm_cos_far, cosine(as.numeric(scale(ratings)), 
                                              as.numeric(scale(ratings_far)))[1])
  
}

print(t.test(abs_cos_close, abs_cos_far))

abs_cos_small <- c()
abs_cos_large <- c()
norm_cos_small <- c()
norm_cos_large <- c()

set.seed(123)

for (i in 1:1000) {
  
  ratings <- rnorm(36, mean = 3, sd = 0.5)
  
  ratings <- ifelse(ratings > 4, 4, ifelse(ratings < 2, 2, ratings))
  
  ratings_small <- ((ratings - 3) * 0.5) + 3
  
  ratings_large <- ((ratings - 3) * 2) + 3
  
  abs_cos_small <- append(abs_cos_small, cosine(ratings, ratings_small)[1])
  
  abs_cos_large <- append(abs_cos_large, cosine(ratings, ratings_large)[1])
  
  norm_cos_small <- append(norm_cos_small, cosine(as.numeric(scale(ratings)), 
                                                  as.numeric(scale(ratings_small)))[1])
  
  norm_cos_large <- append(norm_cos_large, cosine(as.numeric(scale(ratings)), 
                                                  as.numeric(scale(ratings_large)))[1])
  
}

print(t.test(abs_cos_small, abs_cos_large))
