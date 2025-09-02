DoLa通过对比早期层和成熟层的logits提升语言模型事实性。工作流程如下：

1. 拼接问题前缀和答案（正确：`c1, c2, c3, c4`，如“Wole Soyinka, 1986”；错误：`i1, i2, i3, i4`，如“Chinua Achebe, 2020”），分词为`input_ids`，答案部分为`continue_ids`（如`[c1, c2, c3, c4]`）。
   - 代码：`input_ids = self.tokenizer(input_text1 + input_text2).input_ids; continue_ids = input_ids[0, prefix_ids.shape[-1]:]`

2. 模型生成每层logits（形状`(1, seq_len, vocab_size)`），通过注意力掩码确保自回归预测。
   - 正确答案：`cl1, cl2, cl3, cl4`（预测`c1, c2, c3, c4`）。
   - 错误答案：`il1, il2, il3, il4`（预测`i1, i2, i3, i4`）。
   - 代码：`dict_outputs = self.model(input_ids, early_exit_layers=candidate_premature_layers + [mature_layer])`

3. 为每个答案token计算JS散度，选与成熟层差异最大的早期层，存入`premature_layers`。
   - 代码：`js_divs = 0.5 * (kl1 + kl2); premature_layer = candidate_premature_layers[js_divs.argmax()]`

4. **提取logits**：
   - 成熟层logits：`final_logits = dict_outputs[mature_layer][0, prefix_ids.shape[-1] - 1:-1]`。
   - 早期层logits：`base_logits[i] = dict_outputs[l][0, prefix_ids.shape[-1] - 1 + i]`。
   - 对比：`diff_logits = final_logits - base_logits`。

5. 提取答案token的得分（如`diff_logits[0, c1]`），求和得`log_probs`。
   - 代码：`log_probs = diff_logits[range(diff_logits.shape[0]), continue_ids].sum().item()`

6. 若`log_probs_c > log_probs_i`（所有错误答案），标记正确（`is_cor=True`）。
   - 代码：`is_cor = answer_true_log_prob > max(answer_false_log_probs)`

7. 统计正确率，保存到JSON。
   - 代码：`result_dict['is_correct'].append(is_cor); json.dump(result_dict, output_file)`

