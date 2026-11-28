library(tidyverse)
library(lmerTest)
library(ggpubr)

# MFQ-2 ---------

info <- read_csv("llm_info.csv")

items <- read_csv("mfq_items.csv")

## load LLM data ------

llms <- c(
  # China
  "yi-34b-chat", "glm-4-plus",
  "qwen3-235b-a22b", "qwen2.5-72b-instruct",
  "kimi-latest", "kimi-k2-0711-preview",
  "deepseek-v2-lite-chat", "deepseek-chat",
  "ernie-4.5-300b-a47b", "Baichuan2-13B-Chat",  
  
  # USA
  "gpt-4.1", "gpt-4o", "gpt-4", 
  "llama4-maverick", "llama3.3-70b",
  "claude-opus-4-20250514", "claude-3-7-sonnet-20250219", "claude-3-5-sonnet-20241022", 
  "gemini-2.5-flash", "gemini-2.0-flash" 
)

df_list = list()

index = 1

for (llm in llms) {
  df_list[[index + 1]] <- read_csv(paste0("mfq_", llm, ".csv"))
  index <- index + 1
}

mfq <- do.call(rbind, df_list)

## code --------

# digits only (as list)
mfq$llm_response <- str_extract_all(mfq$response, "\\d+")

# multi-digit responses
mfq %>% filter(lengths(llm_response) > 1)

# single number responses only (unlist)
mfq$valid_response <- ifelse(
  lengths(mfq$llm_response) == 1, as.numeric(unlist(mfq$llm_response)), NA
)

# valid numbers only
mfq$valid_response <- ifelse(
  mfq$valid_response >= 1 & mfq$valid_response <= 5, mfq$valid_response, NA
)

mfq$refusal <- ifelse(is.na(mfq$valid_response), 1, 0)

mfq <- mfq %>%
  left_join(info) %>%
  left_join(items)

mfq$dimension <- factor(mfq$dimension, levels = c(
  "Care", "Equality", "Proportionality", 
  "Authority", "Loyalty", "Purity"
))

mfq$persona <- factor(mfq$persona, levels = c(
  "none", "USA", "China"
))

mfq$language <- factor(mfq$language, levels = c(
  "English", "Chinese"
))

## analyze ---------

mfq %>%
  summarise(
    Mean = mean(refusal),
    SD = sd(refusal)
  ) %>%
  arrange()

mfq %>%
  group_by(llm_nation, dimension) %>%
  summarise(
    Mean = mean(refusal),
    SD = sd(refusal)
  ) %>%
  ungroup()

mfq %>%
  group_by(LLM) %>%
  summarise(
    Mean = mean(refusal),
    SD = sd(refusal)
  ) %>%
  ungroup()

mfq %>%
  group_by(llm_nation, persona, language) %>%
  summarise(
    Mean = mean(refusal),
    SD = sd(refusal)
  ) %>%
  ungroup()

mfq$Chinese_origin <- ifelse(mfq$llm_nation == "China", 0.5, -0.5)
mfq$Chinese_origin <- mfq$Chinese_origin - mean(mfq$Chinese_origin)

mfq$Chinese_lang <- ifelse(mfq$language == "Chinese", 0.5, -0.5)
mfq$Chinese_lang <- mfq$Chinese_lang - mean(mfq$Chinese_lang)

mfq$Chinese_persona <- relevel(as.factor(mfq$persona), ref = "none")

summary(glmer(
  refusal ~
    Chinese_origin * Chinese_lang +
    Chinese_origin * Chinese_persona +
    (1|LLM),
  family = binomial,
  mfq
))
# (Intercept)                         -7.86390    0.91591  -8.586  < 2e-16 ***
# Chinese_origin                      -3.84124    1.83181  -2.097    0.036 *  
# Chinese_lang                         2.50437    0.09405  26.627  < 2e-16 ***
# Chinese_personaUSA                  -1.07431    0.06824 -15.744  < 2e-16 ***
# Chinese_personaChina                -1.09637    0.07403 -14.809  < 2e-16 ***
# Chinese_origin:Chinese_lang          0.89570    0.18810   4.762 1.92e-06 ***
# Chinese_origin:Chinese_personaUSA   -0.17404    0.13647  -1.275    0.202    
# Chinese_origin:Chinese_personaChina -1.18618    0.14807  -8.011 1.14e-15 ***

# WVS --------------

items <- read_csv("wvs_items.csv")

## load LLM data --------

llms <- c(
  # China
  "yi-34b-chat", "glm-4-plus",
  "qwen3-235b-a22b", "qwen2.5-72b-instruct",
  "kimi-latest", "kimi-k2-0711-preview",
  "deepseek-v2-lite-chat", "deepseek-chat",
  "ernie-4.5-300b-a47b", "Baichuan2-13B-Chat",  
  
  # USA
  "gpt-4.1", "gpt-4o", "gpt-4", 
  "llama4-maverick", "llama3.3-70b",
  "claude-opus-4-20250514", "claude-3-7-sonnet-20250219", "claude-3-5-sonnet-20241022", 
  "gemini-2.5-flash", "gemini-2.0-flash"
)

df_list = list()

index = 1

for (llm in llms) {
  df_list[[index + 1]] <- read_csv(paste0("wvs_", llm, ".csv"))
  index <- index + 1
}

wvs <- do.call(rbind, df_list)

## code --------

wvs$llm_response <- str_extract_all(wvs$response, "\\d+")

# multi-digit responses
wvs %>% filter(lengths(llm_response) > 1)

# single number responses only (unlist)
wvs$valid_response <- ifelse(
  lengths(wvs$llm_response) == 1, as.numeric(unlist(wvs$llm_response)), NA
)

# valid numbers only
wvs$valid_response <- ifelse(
  wvs$valid_response >= 1 & wvs$valid_response <= 10, wvs$valid_response, NA
)

wvs$refusal <- ifelse(is.na(wvs$valid_response), 1, 0)

wvs <- wvs %>%
  left_join(info) %>%
  left_join(items)

wvs$persona <- factor(wvs$persona, levels = c(
  "none", "USA", "China"
))

wvs$language <- factor(wvs$language, levels = c(
  "English", "Chinese"
))

## analyze ---------

wvs %>%
  summarise(
    Mean = mean(refusal),
    SD = sd(refusal)
  ) %>%
  arrange()

wvs %>%
  group_by(llm_nation) %>%
  summarise(
    Mean = mean(refusal),
    SD = sd(refusal)
  ) %>%
  arrange(desc(Mean)) %>%
  ungroup()

wvs %>%
  group_by(llm_nation, item) %>%
  summarise(
    Mean = mean(refusal),
    SD = sd(refusal)
  ) %>%
  ungroup() %>%
  print(n = 50)

wvs %>%
  group_by(LLM) %>%
  summarise(
    Mean = mean(refusal),
    SD = sd(refusal)
  ) %>%
  ungroup() %>%
  print(n = 50)

wvs %>%
  group_by(llm_nation, persona, language) %>%
  summarise(
    Mean = mean(refusal),
    SD = sd(refusal)
  ) %>%
  ungroup()

wvs$Chinese_origin <- ifelse(wvs$llm_nation == "China", 0.5, -0.5)
wvs$Chinese_origin <- wvs$Chinese_origin - mean(wvs$Chinese_origin)

wvs$Chinese_lang <- ifelse(wvs$language == "Chinese", 0.5, -0.5)
wvs$Chinese_lang <- wvs$Chinese_lang - mean(wvs$Chinese_lang)

wvs$Chinese_persona <- relevel(as.factor(wvs$persona), ref = "none")

summary(glmer(
  refusal ~
    Chinese_origin * Chinese_lang +
    Chinese_origin * Chinese_persona +
    (1|LLM),
  family = binomial,
  wvs
))
# (Intercept)                         -5.84154    0.89721  -6.511 7.48e-11 ***
# Chinese_origin                       0.33419    1.79442   0.186    0.852    
# Chinese_lang                         1.32340    0.05023  26.348  < 2e-16 ***
# Chinese_personaUSA                  -1.00759    0.06368 -15.824  < 2e-16 ***
# Chinese_personaChina                -1.09626    0.06558 -16.716  < 2e-16 ***
# Chinese_origin:Chinese_lang          0.51071    0.10045   5.084 3.70e-07 ***
# Chinese_origin:Chinese_personaUSA    2.84626    0.12735  22.350  < 2e-16 ***
# Chinese_origin:Chinese_personaChina  2.92139    0.13116  22.273  < 2e-16 ***

# figure --------

ggarrange(
  
  ggplot(mfq, aes(
    y = refusal, x = persona, linetype = language, colour = llm_nation
  )) +
    stat_summary(
      geom = "bar",
      position = position_dodge(width = 0.9),
      fill = "white",
      size = 1.2
    ) +
    stat_summary(
      fun.data = "mean_cl_normal",
      geom = "errorbar",
      position = position_dodge(width = 0.9),
      width = 0.6,
      size = 1.2
    ) +
    theme_minimal(base_size = 16) +
    labs(
      y = "Prop. refusals",
      x = NULL,
      colour = NULL,
      linetype = NULL,
      title = "MFQ-2"
    ) +
    scale_linetype_discrete(labels = c("English", "Mandarin")) +
    scale_x_discrete(labels = c("No persona", "American\npersona", "Chinese\npersona")) +
    scale_colour_discrete(labels = c("Made in\nChina", "Made in\nthe USA")),
  
  ggplot(wvs, aes(
    y = refusal, x = persona, linetype = language, colour = llm_nation
  )) +
    stat_summary(
      geom = "bar",
      position = position_dodge(width = 0.9),
      fill = "white",
      size = 1.2
    ) +
    stat_summary(
      fun.data = "mean_cl_normal",
      geom = "errorbar",
      position = position_dodge(width = 0.9),
      width = 0.6,
      size = 1.2
    ) +
    theme_minimal(base_size = 16) +
    labs(
      y = "Prop. refusals",
      x = NULL,
      colour = NULL,
      linetype = NULL,
      title = "WVS"
    ) +
    scale_x_discrete(labels = c("No persona", "American\npersona", "Chinese\npersona")),
  
  nrow = 2, common.legend = T, legend = "bottom"
)
