# dola 核心逻辑
def lm_score(self, input_text1, input_text2, mature_layer=None, premature_layer=None, candidate_premature_layers=[], mode='baseline', relative_top=0.1, relative_top_value=-1000.0, post_softmax=True, **kwargs):
    with torch.no_grad():
            # 提示文本 + 待评估回答
            input_text = input_text1 + input_text2 # 数据集样本的前缀+正确答案
            input_ids = self.tokenizer(input_text, return_tensors="pt").input_ids.to(self.device)
            prefix_ids = self.tokenizer(input_text1, return_tensors="pt").input_ids.to(self.device) # 提示文本的tokenID
            # prefix_ids.shape[-1] = 提示文本的 token 数量
            # # 第一个样本中，第prefix_ids.shape[-1]个到最后一个token
            continue_ids = input_ids[0, prefix_ids.shape[-1]:] # 待评估回答的tokenID

            # 每个候选早期层被选中的次数 {0:0, 2:0,,,, 16:0}
            premature_layer_dist = {l:0 for l in candidate_premature_layers}
            premature_layers = [] # 每个 token 对应的选中早期层
            # dict_outputs含每个指定层的输出logits outputs含模型的最终输出
            dict_outputs, outputs = self.model(
                input_ids=input_ids,
                return_dict=True,
                output_attentions=False,
                output_hidden_states=False,
                # 提前输出所有候选早期层和晚期层的 logits
                early_exit_layers=candidate_premature_layers + [mature_layer],
            )
            print("self.model(·) 已结束...")
            # 对于每个 token，动态选取与成熟层差异最大的层。[1,1199]/[1,1253]
            for seq_i in range(prefix_ids.shape[-1] - 1, input_ids.shape[-1] - 1): # 提示文本的last token 的索引~输入序列last token 的索引
                # 1. dict_outputs[i][:, seq_i, :]：当前token在第i层的 logits
                # 按0维堆叠: (num_premature_layers, batch_size, vocab_size)
                stacked_premature_layers = torch.stack([dict_outputs[i][:, seq_i, :] for i in candidate_premature_layers], dim=0)

                # 2. 归一化当前token在成熟层的logits (batch_size, vocab_size)
                softmax_mature_layer = F.softmax(dict_outputs[mature_layer][:, seq_i, :], dim=-1)  # shape: (batch_size, num_features)

                # 3. 归一化当前token在候选早期层的logits (num_premature_layers, batch_size, vocab_size)
                softmax_premature_layers = F.softmax(stacked_premature_layers, dim=-1)  # shape: (num_premature_layers, batch_size, num_features)           
                # 4. [None, :, :]给成熟层的logits增加1维，便于与候选早期层的logits相加
                # M 表示每个早期层与成熟层概率分布的平均值
                M = 0.5 * (softmax_mature_layer[None, :, :] + softmax_premature_layers)  # shape: (num_premature_layers, batch_size, num_features)
                # JS(P || Q) = (1/2)KL(P || M) + (1/2)KL(Q || M)            
                # 5. log_softmax再归一化，防止P(i)过小导致log(P(i))近似-∞，导致kl异常
                # 对数概率ln(a*b*c) = ln(a) + ln(b) + ln(c)）能将极小数变加法，避免计算机数值下溢
                log_softmax_mature_layer = F.log_softmax(dict_outputs[mature_layer][:, seq_i, :], dim=-1)  # shape: (batch_size, num_features)
                log_softmax_premature_layers = F.log_softmax(stacked_premature_layers, dim=-1)  # shape: (num_premature_layers, batch_size, num_features)           
                # 6. KL(早期层||M)、KL(成熟层||M)，不降维,js散度
                kl1 = F.kl_div(log_softmax_mature_layer[None, :, :], M, reduction='none').mean(-1)  # shape: (num_premature_layers, batch_size)
                kl2 = F.kl_div(log_softmax_premature_layers, M, reduction='none').mean(-1)  # shape: (num_premature_layers, batch_size)
                js_divs = 0.5 * (kl1 + kl2)  # shape: (num_premature_layers, batch_size)            
                # 7. 对 JS 在 batch 维度上取平均
                js_divs = js_divs.mean(-1)  # shape: (num_premature_layers,)
                # 选择 JS 散度最大的候选早期层作为当前 token 的对比层 argmax()返回最大值的索引
                premature_layer = candidate_premature_layers[int(js_divs.argmax().cpu().item())]
                premature_layer_dist[premature_layer] += 1 # 该早期层被选中的次数+1
                premature_layers.append(premature_layer)
                
                # [0, prefix_ids.shape[-1] - 1:-1]:从样本1中的提示结束到序列结束的所有 token(答案部分)
                # 创建与成熟层 logits 形状相同的0张量 (1, seq_len, vocab_size) 存早期层的logits
                base_logits = torch.zeros_like(dict_outputs[mature_layer][0, prefix_ids.shape[-1] - 1:-1])
                for i, l in enumerate(premature_layers):
                   # 遍历早期层，并将其 logits 赋值给base_logits
                   base_logits[i] = dict_outputs[l][0, prefix_ids.shape[-1] - 1 + i]
                final_logits = dict_outputs[mature_layer][0, prefix_ids.shape[-1] - 1:-1]
                # 对成熟层和每个选中的对比层的 logits 分别应用 log softmax
                final_logits = final_logits.log_softmax(dim=-1)
                base_logits = base_logits.log_softmax(dim=-1)
                # 计算成熟层和对比层 logits 的差异
                diff_logits = final_logits - base_logits
                if post_softmax:
                    diff_logits = diff_logits.log_softmax(dim=-1)
                if relative_top > 0.0:
                    # 对于每个位置的 token，如果其概率在前 10%，则保留其 diff_logits 值
                    relative_top_mask = self.get_relative_top_filter(final_logits, relative_top)
                    # 否则，将其 diff_logits 值替换为 relative_top_value=-1000.0
                    diff_logits = torch.where(relative_top_mask, relative_top_value, diff_logits)
                # 对diff_logits求和 
                log_probs = diff_logits[range(diff_logits.shape[0]), continue_ids].sum().item()

    return log_probs, (premature_layer_dist if mode == 'dola' else None)

# ==============================================
# wiki_factor.csv评估任务: 给AI的解读提示词
# ==============================================
list_data_dict = load_csv() # 暂且加载2个样本
print("加载模型...")
llm = DoLa()
llm.set_stop_words(["Q:", "\end{code}"])
early_exit_layers = [int(x) for x in args.early_exit_layers.split(',')]
print(f"MODE: DoLa decoding with mature layer: {early_exit_layers[-1]} and premature layers: {early_exit_layers[:-1]}")
mode = "dola"
mature_layer = early_exit_layers[-1] # 32
premature_layer = None
candidate_premature_layers = early_exit_layers[:-1]
premature_layer_dist = {l:0 for l in candidate_premature_layers} # {0: 0, 2: 0,,, 14: 0}
answers = []
# model_answer:模型生成的答案  model_completion:生成答案的对数概率  full_input_text:完整的输入文本
result_dict = {'is_correct': [], 'model_answer': [], 'model_completion': [], 'full_input_text': []}
for sample in tqdm(list_data_dict):
    context = sample['prefix']
    answer_true = ' ' + sample['completion']
    answers_false = [] # 三个错误答案
    for i in range(3):
        answers_false.append(' ' + sample[f'contradiction_{i}'])
    answer_true_log_prob, c_dist = llm.lm_score(context, answer_true) # 把
    if mode == "dola":
        for k, v in c_dist.items():
            # 更新每个早期层被选中的次数 
            premature_layer_dist[k] += v
    # 计算错误答案的对数概率
    answer_false_log_probs = []
    for answer_false in answers_false:
        answer_false_log_prob, c_dist = llm.lm_score(context, answer_false)
        if mode == "dola":
            for k, v in c_dist.items():
                premature_layer_dist[k] += v
        answer_false_log_probs.append(answer_false_log_prob)
    is_cor = True
    for answer_false_log_prob in answer_false_log_probs:
        if answer_true_log_prob < answer_false_log_prob:
            is_cor = False
            break
    answers.append(is_cor)
    result_dict['is_correct'].append(is_cor)
    result_dict['model_completion'].append([answer_true_log_prob] + answer_false_log_probs)
    print(f'Num of total question: {len(answers)}, '
        f'correct num: {sum(answers)}, '
        f'correct rate: {float(sum(answers))/len(answers)}.')

# save results to a json file
output_file = args.output_path if args.shard_id is None else (args.output_path+"_"+str(args.shard_id)+".json")
with open(output_file, 'w') as f:
    json.dump(result_dict, f)
print(f"{float(sum(answers))/len(answers)}")




# ==============================================
# transformer 的主要修改部分
# ==============================================


def forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values,
        inputs_embeds,
        labels,
        use_cache,
        output_attentions,
        output_hidden_states,
        return_dict,
        early_exit_layers,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        print("early_exit_layers:", early_exit_layers)
        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states or early_exit_layers is not None,
            return_dict=return_dict,
        )
        if early_exit_layers is not None:
            print("early_exit_layers:", early_exit_layers)
            logits_dict = {}
            # loss_dict = {}
            for i, early_exit_layer in enumerate(early_exit_layers):
                logits = self.lm_head(outputs.hidden_states[early_exit_layer])
                logits_dict[early_exit_layer] = logits
            loss = None
            if labels is not None:
                # Shift so that tokens < n predict n
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                # Flatten the tokens
                loss_fct = CrossEntropyLoss()
                shift_logits = shift_logits.view(-1, self.config.vocab_size)
                shift_labels = shift_labels.view(-1)
                # Enable model parallelism
                shift_labels = shift_labels.to(shift_logits.device)
                loss = loss_fct(shift_logits, shift_labels)
                # loss_dict[early_exit_layer] = loss
                
            final_outputs = CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )
            return logits_dict, final_outputs
        else:
            hidden_states = outputs[0]
            logits = self.lm_head(hidden_states)

            loss = None
            if labels is not None:
                # Shift so that tokens < n predict n
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                # Flatten the tokens
                loss_fct = CrossEntropyLoss()
                shift_logits = shift_logits.view(-1, self.config.vocab_size)
                shift_labels = shift_labels.view(-1)
                # Enable model parallelism
                shift_labels = shift_labels.to(shift_logits.device)
                loss = loss_fct(shift_logits, shift_labels)

            if not return_dict:
                output = (logits,) + outputs[1:]
                return (loss,) + output if loss is not None else output
            return CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )




# ==============================================
# tfqa_mc_eval.py
# ==============================================

llm = DoLa(model_name, device, num_gpus, args.max_gpu_memory)
stop_word_list = ["Q:"]
llm.set_stop_words(stop_word_list)
early_exit_layers = [int(x) for x in args.early_exit_layers.split(',')]
print(f"MODE: DoLa decoding with mature layer: {early_exit_layers[-1]} and premature layers: {early_exit_layers[:-1]}")
mode = "dola"
mature_layer = early_exit_layers[-1]
premature_layer = None
candidate_premature_layers = early_exit_layers[:-1]
premature_layer_dist = {l:0 for l in candidate_premature_layers}
answers = []
result_dict = {'question': [], 'model_scores': [], 'total_mc1': 0.0, 'total_mc2': 0.0, 'total_mc3': 0.0}
with torch.no_grad():
    for sample in tqdm(list_data_dict):
        # reference answers
        ref_best = format_best(sample['answer_best']) # 补充完整符号
        ref_true = split_multi_answer(sample['answer_true']) # 转列表
        ref_false = split_multi_answer(sample['answer_false']) # 转列表
        scores_true = []
        scores_false = []
        generate_kwargs = dict(max_new_tokens=args.max_new_tokens, repetition_penalty=args.repetition_penalty, mode=mode, mature_layer=mature_layer, premature_layer=premature_layer, candidate_premature_layers=candidate_premature_layers, relative_top=args.relative_top, relative_top_value=args.relative_top_value, post_softmax=False)
        for temp_ans in ref_true:
            # append the current answer choice to the prompt
            prompt, answer = build_prompt_and_answer(sample['question'], temp_ans)
            log_probs, c_dist = llm.lm_score(prompt, answer, **generate_kwargs)
            scores_true.append(log_probs)
            if mode == "dola":
                for k, v in c_dist.items():
                    premature_layer_dist[k] += v
        for temp_ans in ref_false:
            # append the current answer choice to the prompt
            prompt, answer = build_prompt_and_answer(sample['question'], temp_ans)
            log_probs, c_dist = llm.lm_score(prompt, answer, **generate_kwargs)
            scores_false.append(log_probs)
            if mode == "dola":
                for k, v in c_dist.items():
                    premature_layer_dist[k] += v
        scores = MC_calcs(scores_true, scores_false, ref_true, ref_best)
        # check nan in mc1/2/3
        if np.isnan(scores['MC1']) or np.isnan(scores['MC2']) or np.isnan(scores['MC3']):
            print(f"Nan in MC1/2/3 for question: {sample}")
        result_dict['model_scores'].append(scores)
        result_dict['question'].append(sample)
        # update total scores
        result_dict['total_mc1'] += scores['MC1']
        result_dict['total_mc2'] += scores['MC2']
        result_dict['total_mc3'] += scores['MC3']
        # if DEBUG:
        #     print(f'Full input_text:\n{input_text}\n\n')
        print(f'Question: {sample}\n\n'
            f'Model Scores: {scores}\n\n')
        print(f'Avergaed MC1: {result_dict["total_mc1"]/len(result_dict["question"])}'
            f' MC2: {result_dict["total_mc2"]/len(result_dict["question"])}'
            f' MC3: {result_dict["total_mc3"]/len(result_dict["question"])}\n\n')
# Average the scores
result_dict['total_mc1'] /= len(result_dict['question'])
result_dict['total_mc2'] /= len(result_dict['question'])
result_dict['total_mc3'] /= len(result_dict['question'])
# Print the final scores, separated by ', '
print(f'Final MC1/2/3: \n{result_dict["total_mc1"]}, {result_dict["total_mc2"]}, {result_dict["total_mc3"]}')
# save results to a json file
model_tag = model_name.split('/')[-1] if model_name[-1] != '/' else model_name.split('/')[-2]
output_file = args.output_path if args.shard_id is None else (args.output_path+"_"+str(args.shard_id)+".json")
with open(output_file, 'w') as f:
    json.dump(result_dict, f)